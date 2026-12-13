import math
from argparse import Namespace

import torch

from safe_oel import upstream
from safe_oel.train import build_optimizer, lr_args, load_config, state_checksum


def test_safe_model_parameter_count_and_two_stages():
    m = upstream.build_model()
    assert upstream.count_trainable(m) == 1438274
    assert not hasattr(m, "layer3") and m.fc1.in_features == 512 and m.fc1.out_features == 2
    assert type(m).__module__ == "safe_upstream_resnet"


def test_dwt_path_is_hh_band_resized():
    from pytorch_wavelets import DWTForward
    from torchvision import transforms
    m = upstream.build_model().eval()
    x = torch.rand(2, 3, 256, 256)
    hh = m._preprocess_dwt(x)
    yl, yh = DWTForward(J=1, mode="symmetric", wave="bior1.3")(x)
    ref = transforms.Resize([256, 256])(yh[0][:, :, 2, :, :])
    assert hh.shape == (2, 3, 256, 256) and torch.allclose(hh, ref)
    assert yh[0].shape[2] == 3  # (LH, HL, HH); index 2 is HH


def test_finite_gradients_and_optimizer_groups():
    torch.manual_seed(0)
    m = upstream.build_model()
    cfg = load_config("full")
    opt = build_optimizer(m, cfg)
    wd = sorted({g["weight_decay"] for g in opt.param_groups})
    assert wd == [0.0, 0.01]
    nodecay = [g for g in opt.param_groups if g["weight_decay"] == 0.0][0]
    assert all(p.dim() == 1 for p in nodecay["params"])
    assert opt.defaults["betas"] == (0.9, 0.999) and opt.defaults["eps"] == 1e-8
    loss = upstream.label_smoothing_ce(0.1)(m(torch.rand(4, 3, 256, 256)), torch.tensor([0, 1, 1, 0]))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    before = state_checksum(m.state_dict())
    upstream.adjust_learning_rate(opt, 0.5, lr_args(cfg))
    opt.step()
    assert state_checksum(m.state_dict()) != before


def test_lr_schedule_values():
    cfg = load_config("full")
    assert cfg["effective_batch"] == 128 and math.isclose(cfg["peak_lr"], 0.005)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1)
    a = lr_args(cfg)
    assert upstream.adjust_learning_rate(opt, 0.0, a) == 0.0
    assert math.isclose(upstream.adjust_learning_rate(opt, 0.5, a), 0.0025)
    assert math.isclose(upstream.adjust_learning_rate(opt, 1.0, a), 0.005)
    assert math.isclose(upstream.adjust_learning_rate(opt, 20.0, a), 1e-6)
    assert opt.param_groups[0]["lr"] == 1e-6


def test_variant_configs_differ_only_in_switch():
    a, b = load_config("full"), load_config("no_mask")
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diff == {"variant", "run_id"}
