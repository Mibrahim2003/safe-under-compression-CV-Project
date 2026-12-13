"""Manifest-backed datasets and the deterministic paired epoch sampler.

The classifier never sees paths, filenames or metadata: ``__getitem__`` returns only
the image tensor, the integer label and the row index.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .paths import IMAGES
from .transforms import EvalTransform, PairedTrainTransform, derive_seed, load_rgb_strict

MANIFEST_FIELDS = ["image_id", "split", "source", "generator_group", "class", "label",
                   "relative_path", "width", "height", "format", "file_sha256", "rgb_sha256",
                   "source_id"]


def read_manifest(path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        r["width"] = int(r["width"])
        r["height"] = int(r["height"])
    return rows


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TrainManifestDataset(Dataset):
    """Indexed by ``(row_index, epoch)`` so worker processes always see the epoch."""

    def __init__(self, rows, variant: str, seed: int, image_root: Path = IMAGES):
        self.rows = rows
        self.root = Path(image_root)
        self.tf = PairedTrainTransform(variant, seed)

    def __len__(self):
        return len(self.rows)

    def load(self, i):
        return load_rgb_strict(self.root / self.rows[i]["relative_path"])

    def pre_mask(self, i, epoch):
        r = self.rows[i]
        return self.tf.pre_mask(self.load(i), epoch, r["image_id"])

    def __getitem__(self, key):
        i, epoch = key
        r = self.rows[i]
        x = self.tf(self.load(i), epoch, r["image_id"])
        return x, torch.tensor(r["label"], dtype=torch.long), torch.tensor(i, dtype=torch.long)


class EvalManifestDataset(Dataset):
    def __init__(self, rows, image_root: Path = IMAGES):
        self.rows = rows
        self.root = Path(image_root)
        self.tf = EvalTransform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = self.tf(load_rgb_strict(self.root / r["relative_path"]))
        return x, torch.tensor(r["label"], dtype=torch.long), torch.tensor(i, dtype=torch.long)


def epoch_permutation(n: int, seed: int, epoch: int) -> list[int]:
    g = torch.Generator()
    g.manual_seed(derive_seed(seed, "epoch-perm", epoch))
    return torch.randperm(n, generator=g).tolist()


class EpochMicrobatchSampler:
    """Yields microbatches of ``(index, epoch)`` keys for one epoch; no samples dropped."""

    def __init__(self, n: int, microbatch: int, seed: int, epoch: int):
        self.n, self.mb, self.seed, self.epoch = n, microbatch, seed, epoch

    def batches(self):
        perm = epoch_permutation(self.n, self.seed, self.epoch)
        return [[(i, self.epoch) for i in perm[s:s + self.mb]] for s in range(0, self.n, self.mb)]

    def __iter__(self):
        return iter(self.batches())

    def __len__(self):
        return (self.n + self.mb - 1) // self.mb


def group_plan(num_samples: int, microbatch: int, accum: int):
    """Optimizer groups as lists of microbatch sizes.

    20,000 samples, microbatch 32, accumulation 4 -> 156 groups of [32,32,32,32] and a
    final tail group [32]: 157 optimizer steps per epoch.
    """
    sizes = [min(microbatch, num_samples - s) for s in range(0, num_samples, microbatch)]
    return [sizes[g:g + accum] for g in range(0, len(sizes), accum)]
