"""Single-process SAFE training driver around the official upstream modules.

Replaces upstream ``main_finetune.py``/``engine_finetune.py`` (which assume
``torch.distributed`` with four processes and gather with ``dist.all_gather``) with a
one-GPU loop that keeps the upstream recipe: SAFE resnet50, timm
LabelSmoothingCrossEntropy(0.1), AdamW with upstream no-decay groups, and upstream
``adjust_learning_rate`` (1 warm-up epoch then half-cycle cosine to 1e-6) evaluated at
the fractional epoch at the start of each optimizer update.

Documented departures from upstream:
* gradient accumulation 32 x 4 = 128 effective batch on one GPU (upstream: 32 x 4 GPUs),
  peak LR = 0.01 * 128 / 256 = 0.005 (same rule as upstream ``blr``);
* no sample is dropped: 156 full groups of 128 + one tail group of 32 per epoch
  (157 steps); each microbatch loss is scaled by its size / actual group size;
  upstream drops the last incomplete batch;
* model selection by validation AP (upstream: accuracy at 0.5);
* paired, per-sample-seeded augmentation (see ``transforms.py``).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import random
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import upstream
from .dataset import (EpochMicrobatchSampler, EvalManifestDataset, TrainManifestDataset,
                      file_sha256, group_plan, read_manifest)
from .metrics import binary_metrics
from .paths import CONFIGS, ROOT, RUNS
from .transforms import derive_seed


# --------------------------------------------------------------------------- config
def load_config(variant: str, overrides: dict | None = None) -> dict:
    base = json.loads((CONFIGS / "base.json").read_text())
    switch = json.loads((CONFIGS / f"variant_{variant}.json").read_text())
    cfg = {**base, **switch, **(overrides or {})}
    cfg["effective_batch"] = cfg["microbatch"] * cfg["accum"] * 1
    cfg["peak_lr"] = cfg["blr"] * cfg["effective_batch"] / 256
    return cfg


def canonical_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def code_digest() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "src" / "safe_oel").glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    for rel in ["models/resnet.py", "data/datasets.py", "utils.py", "optim_factory.py"]:
        h.update(rel.encode()); h.update((upstream.UPSTREAM / rel).read_bytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- determinism
def set_determinism(seed: int) -> dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    return dict(seed=seed, cudnn_deterministic=True, cudnn_benchmark=False,
                use_deterministic_algorithms="True (warn_only)",
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)


def rng_state() -> dict:
    np_state = np.random.get_state()
    return dict(python=random.getstate(),
                numpy=(np_state[0], torch.from_numpy(np_state[1].copy()), np_state[2], np_state[3], np_state[4]),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def set_rng_state(s: dict):
    random.setstate(s["python"])
    n = s["numpy"]
    np.random.set_state((n[0], n[1].numpy(), n[2], n[3], n[4]))
    torch.set_rng_state(s["torch"])
    if s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])


def state_checksum(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def atomic_save(obj, path: Path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


# --------------------------------------------------------------------------- init
def init_path(seed: int, root: Path = RUNS) -> Path:
    return Path(root) / f"init_seed{seed}.pt"


def get_initial_state(seed: int, root: Path = RUNS) -> tuple[dict, str]:
    """One fresh SAFE initialisation at ``seed``, saved once and shared by both runs."""
    p = init_path(seed, root)
    if p.exists():
        blob = torch.load(p, map_location="cpu", weights_only=True)
        sd, chk = blob["state_dict"], blob["checksum"]
        assert state_checksum(sd) == chk, "initial state checksum mismatch"
        return sd, chk
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = upstream.build_model()
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    chk = state_checksum(sd)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(dict(state_dict=sd, checksum=chk, seed=seed,
                     n_trainable=upstream.count_trainable(model)), p)
    return sd, chk


# --------------------------------------------------------------------------- pieces
def build_optimizer(model, cfg):
    groups = upstream.get_parameter_groups(model, cfg["weight_decay"])
    # as upstream create_optimizer: per-group weight decay, top-level weight_decay = 0
    return torch.optim.AdamW(groups, lr=cfg["peak_lr"], weight_decay=0.0,
                             betas=tuple(cfg["betas"]), eps=cfg["eps"])


def lr_args(cfg) -> Namespace:
    return Namespace(lr=cfg["peak_lr"], min_lr=cfg["min_lr"],
                     warmup_epochs=cfg["warmup_epochs"], epochs=cfg["epochs"])


def worker_init(worker_id):
    info = torch.utils.data.get_worker_info()
    s = info.seed % (2 ** 32)
    random.seed(s); np.random.seed(s)
    from PIL import ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = False


def make_val_loader(rows, cfg, image_root=None):
    ds = EvalManifestDataset(rows) if image_root is None else EvalManifestDataset(rows, image_root)
    return DataLoader(ds, batch_size=cfg["eval_batch"], shuffle=False,
                      num_workers=cfg["num_workers"], pin_memory=cfg["pin_memory"],
                      worker_init_fn=worker_init)


@torch.inference_mode()
def score_loader(model, loader, device="cuda"):
    model.eval()
    logits, labels, idxs = [], [], []
    for x, y, i in loader:
        out = model(x.to(device, non_blocking=True)).float()
        logits.append(out.cpu()); labels.append(y); idxs.append(i)
    logits = torch.cat(logits); labels = torch.cat(labels); idxs = torch.cat(idxs)
    scores = torch.softmax(logits.double(), dim=1)[:, 1].numpy()
    ce = F.cross_entropy(logits, labels).item()
    return dict(scores=scores, labels=labels.numpy(), idx=idxs.numpy(), ce_loss=ce, logits=logits.numpy())


@contextlib.contextmanager
def run_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another process holds {path}; refusing duplicate training.")
    fh.seek(0); fh.truncate(); fh.write(f"{os.getpid()}\n"); fh.flush()
    try:
        yield
    finally:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN); fh.close()


def grads_finite(model) -> bool:
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True


# --------------------------------------------------------------------------- train
def train(variant: str, run_dir: Path, overrides: dict | None = None, train_rows=None,
          val_rows=None, max_epochs: int | None = None, max_groups_per_epoch: int | None = None,
          log=print, device: str = "cuda", image_root=None, fixture: bool = False):
    cfg = load_config(variant, overrides)
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "val_scores").mkdir(exist_ok=True)
    det = set_determinism(cfg["seed"])
    if device != "cuda":
        assert fixture, "CPU is only allowed for tiny FIXTURE tests; never launch main runs on CPU"
    else:
        assert torch.cuda.is_available(), "CUDA unavailable: never train on CPU"

    tm = ROOT / cfg["train_manifest"]; vm = ROOT / cfg["val_manifest"]
    if train_rows is None:
        train_rows = read_manifest(tm)
    if val_rows is None:
        val_rows = read_manifest(vm)
    ident = dict(config_hash=canonical_hash({k: v for k, v in cfg.items()}),
                 train_manifest_sha256=file_sha256(tm) if tm.exists() else None,
                 val_manifest_sha256=file_sha256(vm) if vm.exists() else None,
                 n_train=len(train_rows), n_val=len(val_rows),
                 code_digest=code_digest(), max_groups_per_epoch=max_groups_per_epoch)
    init_sd, init_chk = get_initial_state(cfg["seed"], run_dir.parent if fixture else RUNS)
    ident["init_checksum"] = init_chk

    model = upstream.build_model().to(device)
    model.load_state_dict(init_sd, strict=True)
    ident["fixture"] = bool(fixture)
    optimizer = build_optimizer(model, cfg)
    criterion = upstream.label_smoothing_ce(cfg["smoothing"])
    largs = lr_args(cfg)
    ds = (TrainManifestDataset(train_rows, variant, cfg["seed"]) if image_root is None
          else TrainManifestDataset(train_rows, variant, cfg["seed"], image_root))
    val_loader = make_val_loader(val_rows, cfg, image_root)
    plan = group_plan(len(train_rows), cfg["microbatch"], cfg["accum"])
    n_mb = sum(len(g) for g in plan)

    state = dict(epoch_done=-1, global_step=0, best_ap=-1.0, best_epoch=None, history=[])
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        for k in ["config_hash", "train_manifest_sha256", "val_manifest_sha256", "init_checksum",
                  "n_train", "n_val", "max_groups_per_epoch"]:
            if ck["ident"].get(k) != ident.get(k):
                raise SystemExit(f"Incompatible resume: {k} differs ({ck['ident'].get(k)} vs {ident.get(k)})")
        if ck["ident"]["code_digest"] != ident["code_digest"]:
            log("WARNING: code digest changed since checkpoint; resuming (logic-affecting changes must invalidate the pair).")
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        set_rng_state(ck["rng"])
        state = ck["state"]
        log(f"Resumed {run_dir.name} after epoch {state['epoch_done']} (step {state['global_step']})")
    else:
        (run_dir / "config.json").write_text(json.dumps(dict(config=cfg, ident=ident, determinism=det,
                                                             torch=torch.__version__), indent=2))

    epochs = cfg["epochs"] if max_epochs is None else max_epochs
    # keep only log rows covered by the checkpoint we start from (drop any partial epoch)
    header = "epoch,group,global_step,lr,group_size,loss_mean,seconds\n"
    sp, mp = run_dir / "steps.csv", run_dir / "metrics.jsonl"
    kept = [l for l in (sp.read_text().splitlines(True)[1:] if sp.exists() else [])
            if int(l.split(",")[0]) <= state["epoch_done"]]
    sp.write_text(header + "".join(kept))
    if mp.exists():
        mp.write_text("".join(l for l in mp.read_text().splitlines(True)
                              if l.strip() and json.loads(l)["epoch"] <= state["epoch_done"]))
    steps_log = open(sp, "a")
    for epoch in range(state["epoch_done"] + 1, epochs):
        t0 = time.time()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train(True)
        sampler = EpochMicrobatchSampler(len(train_rows), cfg["microbatch"], cfg["seed"], epoch)
        assert len(sampler) == n_mb
        g = torch.Generator(); g.manual_seed(derive_seed(cfg["seed"], "loader", epoch))
        loader = DataLoader(ds, batch_sampler=sampler, num_workers=cfg["num_workers"],
                            pin_memory=cfg["pin_memory"], worker_init_fn=worker_init,
                            generator=g, prefetch_factor=4 if cfg["num_workers"] else None)
        it = iter(loader)
        loss_sum, n_seen, groups_done = 0.0, 0, 0
        for gi, sizes in enumerate(plan):
            if max_groups_per_epoch is not None and gi >= max_groups_per_epoch:
                break
            tg = time.time()
            group_size = sum(sizes)
            lr = upstream.adjust_learning_rate(optimizer, epoch + (gi * cfg["accum"]) / n_mb, largs)
            optimizer.zero_grad(set_to_none=True)
            gl = 0.0
            for sz in sizes:
                x, y, _ = next(it)
                assert x.shape[0] == sz, (x.shape, sz)
                x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
                out = model(x)
                loss = criterion(out, y)
                lv = loss.item()
                if not math.isfinite(lv):
                    raise FloatingPointError(f"non-finite loss {lv} at epoch {epoch} group {gi}")
                (loss * (sz / group_size)).backward()
                gl += lv * sz
            if not grads_finite(model):
                raise FloatingPointError(f"non-finite gradient at epoch {epoch} group {gi}")
            optimizer.step()
            if device == "cuda":
                torch.cuda.synchronize()  # honest per-update timing at group boundaries
            state["global_step"] += 1
            groups_done += 1
            loss_sum += gl; n_seen += group_size
            steps_log.write(f"{epoch},{gi},{state['global_step']},{lr:.10g},{group_size},{gl / group_size:.6f},{time.time() - tg:.4f}\n")
        del it, loader
        optimizer.zero_grad(set_to_none=True)  # never carry gradients into the next epoch
        steps_log.flush()
        train_time = time.time() - t0
        tv = time.time()
        val = score_loader(model, val_loader, device)
        vm_ = binary_metrics(val["labels"], val["scores"], 0.5)
        np.save(run_dir / "val_scores" / f"epoch_{epoch:02d}.npy", val["scores"])
        rec = dict(epoch=epoch, train_loss=loss_sum / max(1, n_seen), val_ce_loss=val["ce_loss"],
                   val_ap=vm_["ap"], val_acc_at_0p5=vm_["accuracy"], val_bacc_at_0p5=vm_["balanced_accuracy"],
                   lr_end=optimizer.param_groups[0]["lr"], steps=groups_done, global_step=state["global_step"],
                   train_seconds=train_time, val_seconds=time.time() - tv,
                   peak_alloc_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0,
                   peak_reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30 if device == "cuda" else 0.0,
                   mean_val_score=float(np.mean(val["scores"])))
        if vm_["ap"] != vm_["ap"] or np.std(val["scores"]) < 1e-6:
            log(f"WARNING epoch {epoch}: collapsed or undefined validation predictions")
        state["history"].append(rec)
        state["epoch_done"] = epoch
        improved = vm_["ap"] > state["best_ap"]  # strict: exact ties keep the earlier epoch
        if improved:
            state["best_ap"], state["best_epoch"] = vm_["ap"], epoch
        ck = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state(),
                  state=state, ident=ident, epoch=epoch, sampler=dict(seed=cfg["seed"], next_epoch=epoch + 1),
                  scaler=None)
        atomic_save(ck, run_dir / "last.pt")
        if improved:
            atomic_save(ck, run_dir / "best.pt")
            atomic_save(dict(state_dict=model.state_dict(), epoch=epoch, val_ap=vm_["ap"], variant=variant,
                             init_checksum=init_chk, config_hash=ident["config_hash"]), run_dir / "best_weights.pt")
        with open(run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(json.dumps(rec))
    steps_log.close()
    done = dict(variant=variant, epochs_completed=state["epoch_done"] + 1, best_epoch=state["best_epoch"],
                best_val_ap=state["best_ap"], global_step=state["global_step"])
    if state["epoch_done"] + 1 == epochs:
        (run_dir / "DONE.json").write_text(json.dumps(done, indent=2))
    return done, model


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train one SAFE variant (resumable).")
    ap.add_argument("variant", choices=["full", "no_mask"])
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.variant)
    run_dir = Path(a.run_dir) if a.run_dir else RUNS / cfg["run_id"]
    if (run_dir / "DONE.json").exists():
        print(f"{run_dir} already complete: {(run_dir / 'DONE.json').read_text()}")
        return 0
    with run_lock(RUNS / "train.lock"):
        done, _ = train(a.variant, run_dir, log=lambda s: print(s, flush=True))
    print(json.dumps(done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
