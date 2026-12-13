"""Latency benchmark: both frozen models, same GPU, batch 1, same fixed validation sequence.

30 warm-up forwards, 200 timed forwards with CUDA events, input already on GPU; the
model's own DWT is inside the timed region. Disk/decode time is measured separately.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

from .dataset import EvalManifestDataset, read_manifest
from .inference import load_frozen
from .paths import MANIFESTS, REPORTS, RUNS


def main(warm=30, timed=200):
    rows = read_manifest(MANIFESTS / "val.csv")
    seq = sorted(rows, key=lambda r: r["image_id"])[: warm + timed]
    ds = EvalManifestDataset(seq)
    t = time.perf_counter()
    xs = [ds[i][0] for i in range(len(ds))]
    decode_ms = (time.perf_counter() - t) * 1000 / len(xs)
    xs = [x.unsqueeze(0).cuda() for x in xs]
    models = load_frozen()
    out = dict(device=torch.cuda.get_device_name(), batch_size=1, warmup=warm, timed=timed,
               disk_decode_transform_ms_per_image_cpu=decode_ms)
    for name, m in models.items():
        model = m["model"]
        with torch.inference_mode():
            for x in xs[:warm]:
                model(x)
            torch.cuda.synchronize()
            times = []
            for x in xs[warm:warm + timed]:
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record(); model(x); e.record(); torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
        out[name] = dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                         mean_ms=float(np.mean(times)))
    for name, rid in (("full", "A_full"), ("no_mask", "B_no_mask")):
        hist = [json.loads(l) for l in (RUNS / rid / "metrics.jsonl").read_text().splitlines()]
        out[name].update(train_wall_seconds=sum(h["train_seconds"] + h["val_seconds"] for h in hist),
                         peak_train_alloc_gib=max(h["peak_alloc_gib"] for h in hist),
                         peak_train_reserved_gib=max(h["peak_reserved_gib"] for h in hist))
    (REPORTS / "latency.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
