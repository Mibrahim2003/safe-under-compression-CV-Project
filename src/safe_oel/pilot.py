"""Pilot: official-weight sanity check, debug overfit, paired checks, resume check, throughput.

Uses training data only (plus a small labeled validation batch for the official-weight
inference sanity check, as the brief prescribes). Nothing produced here is a candidate
checkpoint; pilot run directories live under runs/pilot/ and are never frozen.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import upstream
from .dataset import EvalManifestDataset, EpochMicrobatchSampler, TrainManifestDataset, read_manifest
from .inference import sha256_file
from .metrics import binary_metrics
from .paths import MANIFESTS, REPORTS, RUNS, UPSTREAM
from .train import load_config, set_determinism, state_checksum, train

PILOT = RUNS / "pilot"


# ------------------------------------------------------------------ official weights
def official_weights_check(val_rows, n_per_stratum=8, device="cuda") -> dict:
    p = UPSTREAM / "checkpoint" / "checkpoint-best.pth"
    res = dict(path=str(p.relative_to(UPSTREAM.parent.parent)), exists=p.exists())
    if not p.exists():
        res["status"] = "pending: file missing"
        return res
    head = p.read_bytes()[:200]
    res.update(size_bytes=p.stat().st_size, sha256=sha256_file(p),
               is_lfs_pointer=head.startswith(b"version https://git-lfs"),
               provenance="third_party/SAFE git tree at pinned commit 4e99872 (official repository)")
    try:
        blob = torch.load(p, map_location="cpu", weights_only=True)
        res["load_mode"] = "weights_only=True"
    except Exception as e:  # do not fall back to arbitrary pickle execution
        res.update(status=f"pending: weights_only load refused ({type(e).__name__}: {str(e)[:200]})")
        return res
    res["top_level_keys"] = sorted(blob.keys()) if isinstance(blob, dict) else str(type(blob))
    sd = blob.get("model", blob) if isinstance(blob, dict) else blob
    model = upstream.build_model()
    ref_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    got_shapes = {k: tuple(v.shape) for k, v in sd.items()}
    res["shapes_match"] = ref_shapes == got_shapes
    missing, unexpected = model.load_state_dict(sd, strict=True), None
    res["strict_load"] = "ok"
    model = model.to(device).eval()
    # small labeled validation batch, deterministic: first n by rank per stratum
    pick = []
    for key in sorted({(r["class"], r["label"]) for r in val_rows}):
        pick += sorted([r for r in val_rows if (r["class"], r["label"]) == key], key=lambda r: int(r["rank"]))[:n_per_stratum]
    ds = EvalManifestDataset(pick)
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    y = np.array([r["label"] for r in pick])
    with torch.inference_mode():
        wrapper = torch.softmax(model(x.to(device)).double(), 1)[:, 1].cpu().numpy()
    # direct reference: upstream's own eval transform + forward, batch 1, independent code path
    ds_mod = upstream.datasets_module()
    from argparse import Namespace
    _, eval_c = ds_mod.Get_Transforms(Namespace(input_size=256, transform_mode="crop", jpeg_factor=None,
                                                blur_sigma=None, mask_ratio=None, mask_patch_size=None))
    from PIL import Image
    from .paths import IMAGES
    direct = []
    with torch.inference_mode():
        for r in pick:
            xi = eval_c(Image.open(IMAGES / r["relative_path"]).convert("RGB")).unsqueeze(0).to(device)
            direct.append(float(torch.softmax(model(xi).double(), 1)[0, 1]))
    direct = np.array(direct)
    m = binary_metrics(y, wrapper, 0.5)
    res.update(status="done", n_images=len(pick), wrapper_vs_direct_max_abs_diff=float(np.max(np.abs(wrapper - direct))),
               mean_score_real=float(wrapper[y == 0].mean()), mean_score_generated=float(wrapper[y == 1].mean()),
               class_direction_ok=bool(wrapper[y == 1].mean() > wrapper[y == 0].mean()),
               batch_ap=m["ap"], batch_acc_at_0p5=m["accuracy"],
               note="Sanity check only. Never used to initialise or rank student models.")
    return res


# ------------------------------------------------------------------ debug overfit
def debug_overfit(train_rows, device="cuda", n=64, steps=60) -> dict:
    """Fresh model, fixed centre crops, no augmentation: loss must drop. Never a candidate."""
    torch.manual_seed(0)
    pick = train_rows[:: max(1, len(train_rows) // n)][:n]
    ds = EvalManifestDataset(pick)
    x = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    y = torch.tensor([r["label"] for r in pick], device=device)
    model = upstream.build_model().to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit = upstream.label_smoothing_ce(0.1)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = crit(model(x), y); loss.backward(); opt.step()
        losses.append(loss.item())
    return dict(n_images=len(pick), steps=steps, first_loss=losses[0], last_loss=losses[-1],
                min_loss=min(losses), decreased=losses[-1] < 0.5 * losses[0], note="debug only, weights discarded")


# ------------------------------------------------------------------ paired checks
def paired_checks(train_rows, seed=42, n_batches=3, mb=32) -> dict:
    a = TrainManifestDataset(train_rows, "full", seed)
    b = TrainManifestDataset(train_rows, "no_mask", seed)
    out = dict(samples=0, premask_identical=True, b_equals_premask=True, a_changed=0, epochs_checked=[0, 1])
    for epoch in (0, 1):
        batches = EpochMicrobatchSampler(len(train_rows), mb, seed, epoch).batches()[:n_batches]
        for batch in batches:
            for i, e in batch:
                pa, pb = a.pre_mask(i, e), b.pre_mask(i, e)
                xa, xb = a[(i, e)][0], b[(i, e)][0]
                out["samples"] += 1
                out["premask_identical"] &= bool(torch.equal(pa, pb))
                out["b_equals_premask"] &= bool(torch.equal(xb, pb))
                out["a_changed"] += int(not torch.equal(xa, pa))
    # epoch-dependence and eval determinism
    i0 = 0
    out["epoch_changes_augmentation"] = not torch.equal(a.pre_mask(i0, 0), a.pre_mask(i0, 1))
    ev = EvalManifestDataset(train_rows[:8])
    out["eval_tensors_identical_across_calls"] = all(torch.equal(ev[i][0], ev[i][0]) for i in range(8))
    out["ok"] = out["premask_identical"] and out["b_equals_premask"] and 0 < out["a_changed"] < out["samples"]
    return out


# ------------------------------------------------------------------ resume check
def resume_check(train_rows, device="cuda") -> dict:
    """Real training path on a train-only subset: 2 short epochs straight vs 1 + resume."""
    sub = train_rows[::50]  # 400 images, spans all strata
    holdout = train_rows[25::200]  # train-only stand-in for validation in the pilot
    ov = dict(epochs=2)
    res = {}
    for name in ("straight", "resumed"):
        shutil.rmtree(PILOT / f"resume_{name}", ignore_errors=True)
    _, m1 = train("full", PILOT / "resume_straight", overrides=ov, train_rows=sub, val_rows=holdout,
                  max_epochs=2, max_groups_per_epoch=2, log=lambda s: None)
    train("full", PILOT / "resume_resumed", overrides=ov, train_rows=sub, val_rows=holdout,
          max_epochs=1, max_groups_per_epoch=2, log=lambda s: None)
    _, m2 = train("full", PILOT / "resume_resumed", overrides=ov, train_rows=sub, val_rows=holdout,
                  max_epochs=2, max_groups_per_epoch=2, log=lambda s: None)
    sd1, sd2 = m1.state_dict(), m2.state_dict()
    maxdiff = max(float((sd1[k].float() - sd2[k].float()).abs().max()) for k in sd1)
    res.update(bitwise_equal=state_checksum(sd1) == state_checksum(sd2), max_abs_param_diff=maxdiff)
    return res


# ------------------------------------------------------------------ throughput
class GpuSampler(threading.Thread):
    def __init__(self, period=0.5):
        super().__init__(daemon=True)
        self.period, self.samples, self.stop = period, [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                u, mem, pw = [float(v) for v in o.strip().split(",")]
                self.samples.append((time.time(), u, mem, pw))
            except Exception:
                pass
            time.sleep(self.period)


def throughput(train_rows, variant="full", warm=10, timed=60, num_workers=None) -> dict:
    rd = PILOT / f"throughput_{variant}"
    shutil.rmtree(rd, ignore_errors=True)
    holdout = train_rows[7::12][:1600]  # 1,600 train images, same size as the real validation set
    ov = {} if num_workers is None else dict(num_workers=num_workers)
    g = GpuSampler(); g.start()
    t0 = time.time()
    train(variant, rd, overrides=ov, train_rows=train_rows, val_rows=holdout, max_epochs=1,
          max_groups_per_epoch=warm + timed, log=lambda s: None)
    wall = time.time() - t0
    g.stop.set(); g.join()
    import pandas as pd
    steps = pd.read_csv(rd / "steps.csv")
    win = steps.iloc[warm:warm + timed]
    rec = json.loads((rd / "metrics.jsonl").read_text().splitlines()[-1])
    t_start = time.time() - wall
    util = [s[1] for s in g.samples]
    sec = float(win["seconds"].sum())
    ips = float(win["group_size"].sum()) / sec
    cfg = load_config(variant)
    n_train = 20000
    val_s = rec["val_seconds"]
    est_train = 2 * cfg["epochs"] * n_train / ips
    est = est_train + 2 * cfg["epochs"] * val_s + 2 * cfg["epochs"] * 3.0  # + checkpoint overhead (~3 s/epoch)
    return dict(variant=variant, num_workers=cfg["num_workers"] if num_workers is None else num_workers,
                microbatch=cfg["microbatch"], accum=cfg["accum"], warmup_updates=warm, timed_updates=timed,
                images_per_second=ips, seconds_per_update=sec / timed,
                lr_range=[float(win["lr"].min()), float(win["lr"].max())],
                loss_first=float(win["loss_mean"].iloc[0]), loss_last=float(win["loss_mean"].iloc[-1]),
                peak_alloc_gib=rec["peak_alloc_gib"], peak_reserved_gib=rec["peak_reserved_gib"],
                gpu_util_mean=float(np.mean(util)) if util else None,
                gpu_util_median=float(np.median(util)) if util else None,
                gpu_mem_used_max_mib=float(max(s[2] for s in g.samples)) if g.samples else None,
                validation_pass_seconds_1600=val_s,
                estimate_two_runs_seconds=est, estimate_two_runs_hours=est / 3600,
                estimate_formula="2*20*20000/ips + 40*val_pass + 40*3s checkpoint")


def write_report(res: dict):
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "pilot.json").write_text(json.dumps(res, indent=2, default=str))
    o, d, p, r, t = (res.get(k, {}) for k in ("official_weights", "debug_overfit", "paired", "resume", "throughput"))
    lines = ["# Pilot report", "", f"_Generated {res['when']} by `make pilot`. Training data only; nothing here is a candidate._", "",
             "## Official SAFE checkpoint (inference sanity check only)", "",
             f"- Status: **{o.get('status')}**; file `{o.get('path')}`, {o.get('size_bytes')} bytes, SHA-256 `{o.get('sha256')}`",
             f"- LFS pointer: {o.get('is_lfs_pointer')}; load mode: {o.get('load_mode')}; strict load: {o.get('strict_load')}; shapes match: {o.get('shapes_match')}",
             f"- {o.get('n_images')} labeled validation images: mean score real {o.get('mean_score_real', float('nan')):.4f}, generated {o.get('mean_score_generated', float('nan')):.4f}; "
             f"AP {o.get('batch_ap', float('nan')):.4f}; acc@0.5 {o.get('batch_acc_at_0p5', float('nan')):.4f}; class direction ok: {o.get('class_direction_ok')}",
             f"- Wrapper vs direct upstream path max |Δscore|: {o.get('wrapper_vs_direct_max_abs_diff')}",
             "- Never used to initialise either student model and not an equal-budget baseline.", "",
             "## Debug overfit (fixed centre crops, no augmentation)", "",
             f"- {d.get('n_images')} train images, {d.get('steps')} steps: loss {d.get('first_loss', 0):.4f} → {d.get('last_loss', 0):.4f}; decreased: {d.get('decreased')}. Weights discarded.", "",
             "## Paired augmentation checks (real train manifest)", "",
             f"- {p.get('samples')} samples over 3 microbatches × epochs {p.get('epochs_checked')}: pre-mask identical A vs B: {p.get('premask_identical')}; "
             f"B equals pre-mask: {p.get('b_equals_premask')}; A changed by mask: {p.get('a_changed')}/{p.get('samples')}; "
             f"epoch changes augmentation: {p.get('epoch_changes_augmentation')}; eval tensors deterministic: {p.get('eval_tensors_identical_across_calls')}.", "",
             "## Save / resume", "",
             f"- Real training path, train-only subset: uninterrupted vs resumed after epoch 1 — bitwise equal weights: {r.get('bitwise_equal')}, max |Δparam| {r.get('max_abs_param_diff')}.", "",
             "## Throughput and memory (FP32, PyTorch default TF32 settings for cuDNN convs)", ""]
    for tt in (t if isinstance(t, list) else [t]):
        lines += [f"- variant {tt.get('variant')}, microbatch {tt.get('microbatch')} × accum {tt.get('accum')}, workers {tt.get('num_workers')}: "
                  f"**{tt.get('images_per_second', 0):.1f} images/s**, {tt.get('seconds_per_update', 0):.3f} s/update over {tt.get('timed_updates')} updates after {tt.get('warmup_updates')} warm-up; "
                  f"peak allocated {tt.get('peak_alloc_gib', 0):.2f} GiB, reserved {tt.get('peak_reserved_gib', 0):.2f} GiB; GPU util mean {tt.get('gpu_util_mean')}%; "
                  f"max GPU memory used (all processes) {tt.get('gpu_mem_used_max_mib')} MiB; LR {tt.get('lr_range')}; loss {tt.get('loss_first', 0):.4f} → {tt.get('loss_last', 0):.4f}",
                  f"- validation pass (1,600 images, batch 64): {tt.get('validation_pass_seconds_1600', 0):.1f} s",
                  f"- **Estimate for both 20-epoch runs: {tt.get('estimate_two_runs_hours', 0):.2f} h** ({tt.get('estimate_formula')}); data transfer and final evaluation excluded."]
    lines += ["", "## Decision", "", res.get("decision", "")]
    (REPORTS / "pilot.md").write_text("\n".join(lines) + "\n")


def main():
    set_determinism(42)
    tr = read_manifest(MANIFESTS / "train.csv")
    va = read_manifest(MANIFESTS / "val.csv")
    res = dict(when=time.strftime("%Y-%m-%d %H:%M:%S"))
    res["official_weights"] = official_weights_check(va); print(json.dumps(res["official_weights"], indent=1), flush=True)
    res["debug_overfit"] = debug_overfit(tr); print(res["debug_overfit"], flush=True)
    res["paired"] = paired_checks(tr); print(res["paired"], flush=True)
    res["resume"] = resume_check(tr); print(res["resume"], flush=True)
    res["throughput"] = [throughput(tr, "full"), throughput(tr, "no_mask")]
    print(json.dumps(res["throughput"], indent=1), flush=True)
    ok = (res["debug_overfit"]["decreased"] and res["paired"]["ok"] and res["resume"]["bitwise_equal"])
    res["decision"] = ("PROCEED: GPU works, paired checks pass, resume reproduces uninterrupted training, budget recorded."
                       if ok else "STOP: a pilot check failed; see above.")
    write_report(res)
    # reset: pilot artifacts never become candidates; the shared init is regenerated deterministically
    print(res["decision"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
