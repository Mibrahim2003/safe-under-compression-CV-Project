"""Shared inference: used by the locked evaluation, the CLI ``score`` command and the demo.

score = softmax(logits, dim=1)[:, 1]; predict generated iff score >= threshold.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from . import upstream
from .paths import RUNS
from .transforms import EvalTransform, JPEG_QUALITIES, condition_image, load_rgb_strict

CONDITIONS = tuple(JPEG_QUALITIES)  # original, q95, q75, q50
MODELS = ("full", "no_mask")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_weights(path, device="cuda"):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    sd = blob["state_dict"] if "state_dict" in blob else blob["model"]
    model = upstream.build_model()
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), blob


def load_frozen(device="cuda") -> dict:
    """Both frozen student models with their thresholds from runs/frozen.json."""
    frozen = json.loads((RUNS / "frozen.json").read_text())
    out = {}
    for m in MODELS:
        info = frozen["models"][m]
        p = Path(info["weights_path"])
        p = p if p.is_absolute() else RUNS.parent / p
        got = sha256_file(p)
        if got != info["checkpoint_sha256"]:
            raise RuntimeError(f"{m}: checkpoint hash {got} != frozen {info['checkpoint_sha256']}")
        model, _ = load_weights(p, device)
        out[m] = dict(model=model, threshold=float(info["threshold"]), checkpoint_hash=got, epoch=info["epoch"])
    return out


_eval_tf = None


def eval_tensor(img: Image.Image) -> torch.Tensor:
    global _eval_tf
    if _eval_tf is None:
        _eval_tf = EvalTransform()
    return _eval_tf(img)


@torch.inference_mode()
def scores_for_tensor(models: dict, x: torch.Tensor, device="cuda") -> dict:
    """Feed the *same* tensor batch to every model; returns float scores per model."""
    xb = (x if x.dim() == 4 else x.unsqueeze(0)).to(device)
    out = {}
    for name, m in models.items():
        logits = m["model"](xb).float()
        out[name] = torch.softmax(logits.double(), dim=1)[:, 1].cpu().numpy()
    return out


def score_image(models: dict, img: Image.Image, conditions=CONDITIONS, device="cuda") -> list[dict]:
    rows = []
    for c in conditions:
        x = eval_tensor(condition_image(img, c))
        s = scores_for_tensor(models, x, device)
        for name, m in models.items():
            sc = float(s[name][0])
            rows.append(dict(condition=c, model=name, score=sc, threshold=m["threshold"],
                             prediction=int(sc >= m["threshold"])))
    return rows


def hh_map(model, x: torch.Tensor) -> torch.Tensor:
    """The true HH detail map from the model's own forward path (input feature, display only)."""
    with torch.inference_mode():
        return model._preprocess_dwt(x.unsqueeze(0).to(next(model.parameters()).device))[0].cpu()


def score_path(path, device="cuda") -> list[dict]:
    models = load_frozen(device)
    return score_image(models, load_rgb_strict(path), device=device)
