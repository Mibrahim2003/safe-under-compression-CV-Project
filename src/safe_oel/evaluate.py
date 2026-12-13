"""The single locked test evaluation (resumable, keyed).

For every test image and each condition (original, Q95, Q75, Q50) one tensor is built
and fed to both frozen models. Batch size 1 is used so the numbers are exactly those the
CLI and demo produce. Output: ``runs/eval/predictions.csv`` (long table) and
``runs/eval/condition_audit.csv`` (tensor digest per image x condition).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .dataset import file_sha256, read_manifest
from .inference import CONDITIONS, MODELS, load_frozen, scores_for_tensor
from .paths import IMAGES, MANIFESTS, RUNS
from .transforms import EvalTransform, condition_image, load_rgb_strict, needs_padding, tensor_digest

PRED_FIELDS = ["image_id", "generator_group", "source_id", "label", "condition", "model",
               "checkpoint_hash", "score", "threshold", "prediction"]
EVAL_DIR = RUNS / "eval"


class ConditionDataset(Dataset):
    def __init__(self, rows, image_root=IMAGES):
        self.rows, self.root, self.tf = rows, Path(image_root), EvalTransform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = load_rgb_strict(self.root / r["relative_path"])  # decode original bytes once
        xs = torch.stack([self.tf(condition_image(img, c)) for c in CONDITIONS])  # each JPEG from the same RGB
        return xs, i


def read_predictions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run(device="cuda", log=print, out_dir: Path = EVAL_DIR, manifest: Path | None = None, models=None):
    frozen_path = RUNS / "frozen.json"
    frozen = json.loads(frozen_path.read_text())
    manifest = manifest or (MANIFESTS / "test.csv")
    if file_sha256(manifest) != frozen["protocol"]["test_manifest_sha256"]:
        raise SystemExit("test manifest differs from the frozen protocol; refusing to evaluate")
    rows = read_manifest(manifest)
    models = models or load_frozen(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path, audit_path = out_dir / "predictions.csv", out_dir / "condition_audit.csv"
    have = read_predictions(pred_path)
    done_ids = {}
    for p in have:
        done_ids.setdefault(p["image_id"], set()).add((p["condition"], p["model"]))
    complete = {k for k, v in done_ids.items() if len(v) == len(CONDITIONS) * len(MODELS)}
    todo = [i for i, r in enumerate(rows) if r["image_id"] not in complete]
    partial = set(done_ids) - complete
    if partial:  # drop incomplete images' rows so they are rescored as a whole
        have = [p for p in have if p["image_id"] not in partial]
        with open(pred_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=PRED_FIELDS); w.writeheader(); w.writerows(have)
    log(f"evaluate: {len(complete)} images complete, {len(todo)} to score")
    new_pred = not pred_path.exists()
    new_aud = not audit_path.exists()
    pf, af = open(pred_path, "a", newline=""), open(audit_path, "a", newline="")
    pw = csv.DictWriter(pf, fieldnames=PRED_FIELDS)
    aw = csv.DictWriter(af, fieldnames=["image_id", "condition", "tensor_sha256", "needs_padding"])
    if new_pred:
        pw.writeheader()
    if new_aud:
        aw.writeheader()
    ds = ConditionDataset([rows[i] for i in todo])
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)
    t0 = time.time()
    for n, (xs, j) in enumerate(loader):
        r = ds.rows[int(j)]
        xs = xs[0]
        for ci, c in enumerate(CONDITIONS):
            x = xs[ci]
            s = scores_for_tensor(models, x, device)  # identical tensor to both models
            aw.writerow(dict(image_id=r["image_id"], condition=c, tensor_sha256=tensor_digest(x),
                             needs_padding=int(needs_padding(r["width"], r["height"]))))
            for m in MODELS:
                sc = float(s[m][0])
                pw.writerow(dict(image_id=r["image_id"], generator_group=r["generator_group"],
                                 source_id=r["source_id"], label=r["label"], condition=c, model=m,
                                 checkpoint_hash=models[m]["checkpoint_hash"], score=repr(sc),
                                 threshold=repr(models[m]["threshold"]),
                                 prediction=int(sc >= models[m]["threshold"])))
        if n % 200 == 0:
            pf.flush(); af.flush()
            log(f"  {n + 1}/{len(todo)} images, {time.time() - t0:.0f}s")
    pf.close(); af.close()
    return verify(rows, pred_path)


def verify(rows, pred_path) -> dict:
    preds = read_predictions(pred_path)
    n = len(rows)
    assert len(preds) == n * len(CONDITIONS) * len(MODELS), (len(preds), n)
    keys = [(p["image_id"], p["condition"], p["model"]) for p in preds]
    assert len(set(keys)) == len(keys), "duplicate prediction keys"
    ids = sorted(r["image_id"] for r in rows)
    for c in CONDITIONS:
        a = sorted(p["image_id"] for p in preds if p["condition"] == c and p["model"] == "full")
        b = sorted(p["image_id"] for p in preds if p["condition"] == c and p["model"] == "no_mask")
        assert a == b == ids, f"ordered IDs differ after keyed join for {c}"
    return dict(rows=len(preds), images=n, expected=n * 8, ok=True)


def main():
    res = run(log=lambda s: print(s, flush=True))
    (EVAL_DIR / "verify.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
