"""Adapter that loads the pinned, unmodified upstream SAFE modules by file path.

Why by path: the upstream files use top-level names such as ``models``, ``data`` and
``utils`` that collide with other packages. Loading them under private module names
guarantees that we get *SAFE's* two-stage resnet50 and *SAFE's* RandomMask, never
torchvision's ResNet-50 or some other ``data`` package.

Student-side changes are confined to this repository's ``src/safe_oel``; nothing in
``third_party/SAFE`` is edited. Side effects of importing upstream code are undone
here: ``data/datasets.py`` sets ``PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True`` at import
time; we restore strict PIL loading immediately afterwards.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from functools import lru_cache

from PIL import ImageFile

from .paths import UPSTREAM, SAFE_COMMIT


def _load(name: str, relpath: str) -> types.ModuleType:
    path = UPSTREAM / relpath
    if not path.exists():
        raise FileNotFoundError(f"Upstream file missing: {path}. Clone SAFE at {SAFE_COMMIT}.")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=None)
def resnet_module() -> types.ModuleType:
    return _load("safe_upstream_resnet", "models/resnet.py")


@lru_cache(maxsize=None)
def datasets_module() -> types.ModuleType:
    mod = _load("safe_upstream_datasets", "data/datasets.py")
    # Upstream enables permissive loading of truncated files. Restore strict behaviour.
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    return mod


@lru_cache(maxsize=None)
def utils_module() -> types.ModuleType:
    return _load("safe_upstream_utils", "utils.py")


@lru_cache(maxsize=None)
def optim_factory_module() -> types.ModuleType:
    return _load("safe_upstream_optim_factory", "optim_factory.py")


def build_model(num_classes: int = 2):
    """The official SAFE model: upstream ``models.resnet.resnet50(pretrained=False)``."""
    return resnet_module().resnet50(pretrained=False, num_classes=num_classes)


def RandomMask(**kw):
    return datasets_module().RandomMask(**kw)


def get_parameter_groups(model, weight_decay):
    """Upstream no-decay grouping (1-D params and biases get weight_decay 0)."""
    return optim_factory_module().get_parameter_groups(model, weight_decay, skip_list=())


def adjust_learning_rate(optimizer, epoch_float, args):
    """Upstream half-cycle cosine with linear warm-up, called with a fractional epoch."""
    return utils_module().adjust_learning_rate(optimizer, epoch_float, args)


def label_smoothing_ce(smoothing: float = 0.1):
    from timm.loss import LabelSmoothingCrossEntropy  # same import as upstream main_finetune.py
    return LabelSmoothingCrossEntropy(smoothing=smoothing)


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
