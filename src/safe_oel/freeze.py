"""Freeze both models: validation-AP checkpoint, balanced-accuracy threshold, hashes, protocol.

Selection rule fixed before results (brief §5): highest validation AP, exact ties to
the earlier epoch; for that checkpoint alone the threshold maximising validation
balanced accuracy over unique score cutoffs, the all-negative endpoint and 0.5; ties
closest to 0.5, then lower. Writes ``runs/frozen.json`` (read-only afterwards).
"""
from __future__ import annotations

import json
import os
import stat
import sys
import time

import numpy as np
import PIL
from PIL import features
from torch.utils.data import DataLoader

from .dataset import EvalManifestDataset, file_sha256, read_manifest
from .inference import load_weights, sha256_file
from .metrics import binary_metrics, select_threshold
from .paths import MANIFESTS, ROOT, RUNS
from .train import load_config, score_loader

RUN_IDS = {"full": "A_full", "no_mask": "B_no_mask"}


def select_epoch(metrics_rows) -> int:
    best, best_ep = -1.0, None
    for r in sorted(metrics_rows, key=lambda r: r["epoch"]):
        if r["val_ap"] > best:  # strict: ties keep the earlier epoch
            best, best_ep = r["val_ap"], r["epoch"]
    return best_ep


def freeze(device="cuda", runs_root=RUNS, log=print) -> dict:
    out_path = runs_root / "frozen.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; frozen selections are immutable.")
    val_rows = read_manifest(MANIFESTS / "val.csv")
    models = {}
    for variant, rid in RUN_IDS.items():
        rd = runs_root / rid
        done = json.loads((rd / "DONE.json").read_text())
        cfg = load_config(variant)
        assert done["epochs_completed"] == cfg["epochs"], f"{rid} incomplete"
        hist = [json.loads(l) for l in (rd / "metrics.jsonl").read_text().splitlines() if l.strip()]
        assert sorted(h["epoch"] for h in hist) == list(range(cfg["epochs"])), f"{rid}: epoch log incomplete"
        ep = select_epoch(hist)
        assert ep == done["best_epoch"], (ep, done["best_epoch"])
        wpath = rd / "best_weights.pt"
        model, blob = load_weights(wpath, device)
        assert blob["epoch"] == ep
        loader = DataLoader(EvalManifestDataset(val_rows), batch_size=1, shuffle=False, num_workers=4)
        val = score_loader(model, loader, device)
        saved = np.load(rd / "val_scores" / f"epoch_{ep:02d}.npy")
        parity = float(np.max(np.abs(saved - val["scores"])))
        thr = select_threshold(val["labels"], val["scores"])
        at_thr = binary_metrics(val["labels"], val["scores"], thr["threshold"])
        at_half = binary_metrics(val["labels"], val["scores"], 0.5)
        np.save(rd / "val_scores_frozen_bs1.npy", val["scores"])
        models[variant] = dict(run_id=rid, epoch=ep, weights_path=str(wpath.relative_to(ROOT)),
                               checkpoint_sha256=sha256_file(wpath), val_ap=at_thr["ap"],
                               threshold=thr["threshold"], threshold_selection=thr,
                               val_at_threshold=at_thr, val_at_0p5=at_half,
                               val_scores_batch64_vs_batch1_max_abs_diff=parity,
                               init_checksum=blob["init_checksum"], config_hash=blob["config_hash"])
        log(f"{variant}: epoch {ep} val AP {at_thr['ap']:.4f} threshold {thr['threshold']:.6g} "
            f"bacc {thr['balanced_accuracy']:.4f} (bs parity {parity:.2e})")
    protocol = dict(
        test_manifest_sha256=file_sha256(MANIFESTS / "test.csv"),
        val_manifest_sha256=file_sha256(MANIFESTS / "val.csv"),
        train_manifest_sha256=file_sha256(MANIFESTS / "train.csv"),
        conditions=["original", "q95", "q75", "q50"],
        jpeg=dict(encoder="Pillow Image.save(format='JPEG', quality=q) defaults: baseline, optimize=False, "
                          "default chroma subsampling; encode full-size decoded RGB once, reopen, convert RGB, "
                          "then CenterCrop(256)", pillow=PIL.__version__, libjpeg=features.version("jpg"),
                  libjpeg_turbo=features.check_feature("libjpeg_turbo")),
        eval_batch_size=1, score="softmax(logits)[:,1]", decision="generated iff score >= threshold",
        sensitivity="fixed threshold 0.5 reported separately",
        bootstrap=dict(draws=2000, seed=2025, stratified_by="true label", pairs="none documented"),
        primary="full minus no_mask AP on original files per unseen generator; unweighted mean descriptive",
        frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    res = dict(models=models, protocol=protocol)
    out_path.write_text(json.dumps(res, indent=2))
    os.chmod(out_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return res


def config_diff(runs_root=RUNS) -> str:
    """reports/config_diff.md: every config/identity/determinism field of A vs B."""
    from .paths import REPORTS
    a = json.loads((runs_root / "A_full" / "config.json").read_text())
    b = json.loads((runs_root / "B_no_mask" / "config.json").read_text())
    flat = lambda d, p="": {f"{p}{k}": v for k, v in d.items()} if not any(isinstance(v, dict) for v in d.values()) else \
        {kk: vv for k, v in d.items() for kk, vv in (flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v}).items()}
    fa, fb = flat(a), flat(b)
    keys = sorted(set(fa) | set(fb))
    diff = [k for k in keys if fa.get(k) != fb.get(k)]
    L = ["# Configuration diff: A (full) vs B (no_mask)", "", f"{len(keys)} fields compared; {len(diff)} differ.", "",
         "| field | A_full | B_no_mask |", "|---|---|---|"]
    L += [f"| {k} | `{fa.get(k)}` | `{fb.get(k)}` |" for k in diff]
    L += ["", "Identical fields include: " + ", ".join(f"`{k}`" for k in keys if k not in diff), ""]
    allowed = {"config.variant", "config.run_id", "ident.config_hash"}
    snap = runs_root / "training_path_sha256_at_A_start.txt"
    if "ident.code_digest" in diff and snap.exists():
        import hashlib
        bad = [ln.split()[1] for ln in snap.read_text().splitlines()
               if hashlib.sha256((ROOT / ln.split()[1]).read_bytes()).hexdigest() != ln.split()[0]]
        L.append("")
        L.append("`ident.code_digest` covers every module in src/safe_oel, including report/audit/CLI code edited while "
                 "run A trained. The training-path files (train, dataset, transforms, upstream adapter, metrics, paths, "
                 "configs and the four upstream files) were hashed when run A started "
                 "(runs/training_path_sha256_at_A_start.txt): " +
                 ("**all unchanged**, so both runs executed identical training code." if not bad else
                  f"**changed: {bad}** — the pair is invalid."))
        if not bad:
            allowed.add("ident.code_digest")
    L.append("")
    L.append("**Verdict:** only the switch (and the hash that covers it) differs." if set(diff) <= allowed else
             f"**Verdict: UNEXPECTED differences {sorted(set(diff) - allowed)} — the pair is invalid.**")
    text = "\n".join(L) + "\n"
    (REPORTS / "config_diff.md").write_text(text)
    assert set(diff) <= allowed, sorted(set(diff) - allowed)
    return text


def main():
    config_diff()
    res = freeze(log=lambda s: print(s, flush=True))
    print(json.dumps({k: {kk: v[kk] for kk in ("epoch", "threshold", "val_ap", "checkpoint_sha256")}
                      for k, v in res["models"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
