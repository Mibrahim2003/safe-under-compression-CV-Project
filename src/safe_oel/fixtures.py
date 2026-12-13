"""Tiny generated FIXTURE images and manifests for offline tests and UI development.

Everything produced here is synthetic noise/gradients written under ``data/fixtures``
and tagged ``FIXTURE`` in ``source_id``. It is never experiment data, never placed in
``manifests/`` and never reported as a result.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from .acquire import sha256_bytes
from .data_pipeline import ALL_FIELDS, make_image_id, write_csv
from .paths import FIXTURES
from .transforms import rgb_digest


def _real_like(rng, w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * rng.uniform(0.2, 1)) % 256, (yy * rng.uniform(0.2, 1)) % 256,
                     ((xx + yy) * rng.uniform(0.1, 0.5)) % 256], -1)
    return np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8)


def _fake_like(rng, w, h):
    a = rng.integers(0, 256, (h // 2, w // 2, 3), dtype=np.uint8)
    return np.kron(a, np.ones((2, 2, 1), dtype=np.uint8))[:h, :w]  # checkerboard-ish upsampling trace


def make_fixture_set(root: Path = FIXTURES, n_per_stratum=dict(train=4, val=3, test=3), classes=("car", "cat"),
                     generators=("genA", "genB"), seed=0):
    rng = np.random.default_rng(seed)
    img_root = root / "images"
    out = {}
    for split in ("train", "val", "test"):
        rows = []
        groups = [("progan", c) for c in classes] if split != "test" else \
                 [("progan", c) for c in classes] + [(g, "coco") for g in generators]
        for group, cls in groups:
            for label in (0, 1):
                for k in range(n_per_stratum[split]):
                    w, h = (256 + 24, 256 + 8) if k % 3 else (240, 300)  # some need padding
                    arr = (_fake_like if label else _real_like)(rng, w, h)
                    im = Image.fromarray(arr, "RGB")
                    buf = io.BytesIO()
                    fmt = "JPEG" if (label == 0 and group != "progan") else "PNG"
                    im.save(buf, format=fmt, **({"quality": 90} if fmt == "JPEG" else {}))
                    data = buf.getvalue()
                    member = f"{group}/{cls}/{label}/{k:03d}.{fmt.lower()}"
                    rel = f"{split}/{member}"
                    p = img_root / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(data)
                    src = ("lsun" if group == "progan" else "coco") if label == 0 else group
                    rows.append({"image_id": make_image_id(split, "FIXTURE", member), "split": split, "source": src,
                                 "generator_group": group, "class": cls if group == "progan" else
                                 ("coco" if label == 0 else "generated"), "label": label,
                                 "relative_path": rel, "width": w, "height": h, "format": fmt,
                                 "file_sha256": sha256_bytes(data),
                                 "rgb_sha256": rgb_digest(Image.open(io.BytesIO(data)).convert("RGB")),
                                 "source_id": f"FIXTURE:{split}:{member}", "archive": "FIXTURE",
                                 "member_path": member, "rank": k, "rank_key": "", "pil_mode": "RGB",
                                 "needs_padding": int(w < 256 or h < 256), "prompt_index": ""})
        write_csv(root / f"{split}.csv", rows, ALL_FIELDS)
        out[split] = rows
    return out
