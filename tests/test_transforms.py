import io

import numpy as np
import torch
from PIL import Image

from safe_oel.dataset import TrainManifestDataset, epoch_permutation, group_plan
from safe_oel.transforms import (EvalTransform, PairedTrainTransform, center_crop_box, condition_image,
                                 jpeg_roundtrip, upstream_pipelines)
from safe_oel import upstream


def test_upstream_pipeline_order():
    shared, mask, ev = upstream_pipelines()
    names = [type(t).__name__ for t in shared]
    assert names == ["RandomCrop", "RandomHorizontalFlip", "RandomRotation", "ColorJitter", "ToTensor"]
    assert shared[0].pad_if_needed and shared[0].size == (256, 256)
    assert shared[2].degrees == [-180.0, 180.0] and shared[2].fill == 0
    cj = shared[3]
    assert cj.brightness == (0.5, 1.5) and cj.contrast == (0.5, 1.5) and cj.saturation == (0.5, 1.5) and cj.hue is None
    assert [type(t).__name__ for t in ev.transforms] == ["CenterCrop", "ToTensor"]
    assert type(mask).__name__ == "RandomMask"


def test_mask_on_all_ones():
    m = upstream.RandomMask(ratio=(0.0, 0.75), patch_size=16, p=1.0)
    import random
    random.seed(3)
    x = torch.ones(3, 256, 256)
    y = m(x)
    assert torch.equal(y[0], y[1]) and torch.equal(y[1], y[2])  # same cells across channels
    cells = y[0].reshape(16, 16, 16, 16).permute(0, 2, 1, 3).reshape(256, 256)
    per_cell = y[0].unfold(0, 16, 16).unfold(1, 16, 16)  # 16x16 grid of 16x16 cells
    s = per_cell.sum(dim=(-1, -2))
    assert set(s.unique().tolist()) <= {0.0, 256.0}  # each cell all-zero or all-one
    assert (s == 0).sum() <= int(0.75 * 256)


def _img(seed=0, w=300, h=280):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")


def test_paired_premask_identical_and_mask_only_in_A():
    a, b = PairedTrainTransform("full", 42), PairedTrainTransform("no_mask", 42)
    changed = 0
    for i in range(40):
        img = _img(i)
        pa, pb = a.pre_mask(img, 0, f"id{i}"), b.pre_mask(img, 0, f"id{i}")
        assert torch.equal(pa, pb)
        xa, xb = a(img, 0, f"id{i}"), b(img, 0, f"id{i}")
        assert torch.equal(xb, pb)
        changed += int(not torch.equal(xa, pa))
    assert 5 < changed < 40  # p=0.5 masking hits some but not all samples


def test_mask_stream_does_not_shift_shared_stream_and_epoch_matters():
    a = PairedTrainTransform("full", 42)
    img = _img(1)
    p1 = a.pre_mask(img, 0, "x")
    a(img, 0, "y")  # consumes mask randomness
    assert torch.equal(a.pre_mask(img, 0, "x"), p1)
    assert not torch.equal(a.pre_mask(img, 1, "x"), p1)
    state = torch.get_rng_state()
    a(img, 2, "x")
    assert torch.equal(torch.get_rng_state(), state)  # global RNG untouched


def test_dataset_workers_see_epoch(fixture_set):
    root, rows = fixture_set
    ds = TrainManifestDataset(rows["train"], "no_mask", 42, root / "images")
    loader = torch.utils.data.DataLoader(ds, batch_sampler=[[(0, 0), (1, 0)], [(0, 1), (1, 1)]], num_workers=2)
    b0, b1 = list(loader)
    assert not torch.equal(b0[0], b1[0])
    assert torch.equal(b0[0][0], ds[(0, 0)][0])


def test_center_crop_and_padding():
    ev = EvalTransform()
    img = _img(0, 300, 280)
    x = ev(img)
    assert x.shape == (3, 256, 256)
    l, t, r, b = center_crop_box(300, 280)
    ref = torch.from_numpy(np.asarray(img)[t:b, l:r]).permute(2, 0, 1).float() / 255
    assert torch.allclose(x, ref)
    small = ev(_img(0, 200, 300))
    assert small.shape == (3, 256, 256) and float(small[:, :, :20].abs().sum()) == 0.0  # zero padding


def test_jpeg_conditions():
    img = _img(0, 320, 300)
    for q in (95, 75, 50):
        j = jpeg_roundtrip(img, q)
        assert j.size == img.size and j.mode == "RGB"
        buf = io.BytesIO(); img.save(buf, format="JPEG", quality=q); buf.seek(0)
        assert np.array_equal(np.asarray(j), np.asarray(Image.open(buf).convert("RGB")))
    assert condition_image(img, "original") is img
    # compress full image then crop != crop then compress (we must do the former)
    ev = EvalTransform()
    full_then_crop = ev(jpeg_roundtrip(img, 50))
    crop_then_full = ev(jpeg_roundtrip(img.crop(center_crop_box(320, 300)), 50))
    assert not torch.equal(full_then_crop, crop_then_full)


def test_epoch_permutation_and_group_plan():
    assert epoch_permutation(100, 42, 0) == epoch_permutation(100, 42, 0)
    assert epoch_permutation(100, 42, 0) != epoch_permutation(100, 42, 1)
    plan = group_plan(20000, 32, 4)
    assert len(plan) == 157 and plan[-1] == [32] and all(sum(g) == 128 for g in plan[:-1])
    assert sum(map(sum, plan)) == 20000
