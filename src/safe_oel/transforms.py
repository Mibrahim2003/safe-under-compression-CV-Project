"""Paired SAFE transforms.

The transform objects are taken from upstream ``data.datasets.Get_Transforms`` with
``transform_mode='crop'`` and ``input_size=256`` so defaults and order are upstream's:

    train: RandomCrop(256, pad_if_needed=True) -> RandomHorizontalFlip(0.5)
           -> RandomRotation(180) -> ColorJitter(0.5, 0.5, 0.5) -> ToTensor
           -> RandomMask(ratio=(0.0, 0.75), patch_size=16, p=0.5)
    eval:  CenterCrop(256) -> ToTensor

Variant **A / full** keeps the final RandomMask, variant **B / no_mask** replaces only
that final operation with identity. (Upstream's ``--mask_ratio``/``--mask_patch_size``
flags append a mask to the *eval* pipeline and do not remove the training mask.)

Pairing: the shared augmentations draw from torch's CPU RNG, which we seed per sample
as a function of (seed, epoch, image_id) inside an isolated ``fork_rng`` context. The
mask draws from Python's ``random`` (as upstream RandomMask does) seeded from a
separate stream, inside a save/restore context. Hence A and B see bit-identical
pre-mask tensors and the mask stream never shifts the shared stream.
"""
from __future__ import annotations

import hashlib
import io
import random
from argparse import Namespace
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image

from . import upstream

INPUT_SIZE = 256
VARIANTS = ("full", "no_mask")


def derive_seed(*parts) -> int:
    """Stable 63-bit seed from arbitrary parts (never Python hash())."""
    s = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "big") & ((1 << 63) - 1)


def _upstream_args() -> Namespace:
    return Namespace(input_size=INPUT_SIZE, transform_mode="crop", jpeg_factor=None,
                     blur_sigma=None, mask_ratio=None, mask_patch_size=None)


def upstream_pipelines():
    """(shared_train_list, mask_op, eval_compose) built by upstream code."""
    ds = upstream.datasets_module()
    train_c, eval_c = ds.Get_Transforms(_upstream_args())
    ops = list(train_c.transforms)
    mask = ops[-1]
    assert isinstance(mask, ds.RandomMask), type(mask)
    assert mask.ratio == (0.0, 0.75) and mask.patch_size == 16 and mask.p == 0.5
    return ops[:-1], mask, eval_c


@contextmanager
def isolated_python_random(seed: int):
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


class PairedTrainTransform:
    def __init__(self, variant: str, seed: int):
        assert variant in VARIANTS, variant
        self.variant = variant
        self.seed = seed
        shared, mask, _ = upstream_pipelines()
        self.shared = shared
        self.mask = mask

    def pre_mask(self, img: Image.Image, epoch: int, image_id: str) -> torch.Tensor:
        s = derive_seed(self.seed, "shared-aug", epoch, image_id)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(s)
            with isolated_python_random(s):
                x = img
                for op in self.shared:
                    x = op(x)
        return x

    def apply_mask(self, x: torch.Tensor, epoch: int, image_id: str) -> torch.Tensor:
        if self.variant == "no_mask":
            return x
        s = derive_seed(self.seed, "mask", epoch, image_id)
        with isolated_python_random(s), torch.random.fork_rng(devices=[]):
            torch.manual_seed(s)
            return self.mask(x)

    def __call__(self, img, epoch, image_id):
        return self.apply_mask(self.pre_mask(img, epoch, image_id), epoch, image_id)


class EvalTransform:
    """Upstream eval: CenterCrop(256) then ToTensor. No randomness, no mask."""

    def __init__(self):
        _, _, eval_c = upstream_pipelines()
        self.compose = eval_c

    def __call__(self, img):
        return self.compose(img)


JPEG_QUALITIES = {"original": None, "q95": 95, "q75": 75, "q50": 50}


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    """Encode the full-size decoded RGB once to in-memory JPEG with Pillow, reopen, RGB.

    Mirrors upstream RandomJPEG: ``img.save(buffer, format='JPEG', quality=quality)``
    with Pillow defaults (no optimize, baseline, default 4:2:0 subsampling).
    """
    assert img.mode == "RGB"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def condition_image(img: Image.Image, condition: str) -> Image.Image:
    q = JPEG_QUALITIES[condition]
    return img if q is None else jpeg_roundtrip(img, q)


def center_crop_box(w: int, h: int, size: int = INPUT_SIZE):
    """Box (left, top, right, bottom) of torchvision CenterCrop in source coordinates.

    Matches torchvision's rounding: top = int(round((h - size) / 2.0)).
    Negative values mean zero padding is added on that side.
    """
    top = int(round((h - size) / 2.0))
    left = int(round((w - size) / 2.0))
    return left, top, left + size, top + size


def needs_padding(w: int, h: int, size: int = INPUT_SIZE) -> bool:
    return w < size or h < size


def tensor_digest(x: torch.Tensor) -> str:
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_rgb_strict(path_or_bytes) -> Image.Image:
    """Decode with PIL strictly (truncated files raise), convert to RGB."""
    from PIL import ImageFile
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False, "strict PIL loading must be enabled"
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    with Image.open(src) as im:
        im.load()
        return im.convert("RGB")


def rgb_digest(img: Image.Image) -> str:
    """SHA-256 of decoded RGB pixels including dimensions."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h = hashlib.sha256(f"{arr.shape[1]}x{arr.shape[0]}|".encode())
    h.update(arr.tobytes())
    return h.hexdigest()
