"""Environment doctor: GPU, real SAFE forward/backward through the DWT, env lock, disk plan."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time

from .paths import DATA, REPORTS, ROOT, SAFE_COMMIT, UPSTREAM

GiB = 2 ** 30


def disk_plan() -> dict:
    du = shutil.disk_usage(ROOT)
    plan = {  # peak simultaneous bytes still to be written by this project (estimates, GiB)
        "progan_val_zip": 0.78, "progan_testset_zip": 0.78,
        "train_images_20k_plus_alternates": 2.2, "val_test_images": 0.6,
        "ditfake_selected_with_alternates": 3.5, "checkpoints_logs_two_runs": 0.3,
        "reports_and_figures": 0.3,
    }
    need = sum(plan.values())
    reserve = 30.0
    return dict(free_gib=du.free / GiB, total_gib=du.total / GiB, planned_peak_gib=need,
                reserve_gib=reserve, ok=du.free / GiB - need >= reserve, items=plan,
                rejected_alternative=("download 69.8 GiB volumes + extract 69.8 GiB inner zip: "
                                      "139.6 GiB + 30 GiB reserve > free"))


def gpu_check() -> dict:
    import torch
    from . import upstream
    assert torch.cuda.is_available(), "CUDA unavailable. Diagnose before training."
    dev = torch.device("cuda")
    x = torch.randn(128, 128, device=dev, requires_grad=True)
    (x @ x.T).mean().backward(); torch.cuda.synchronize()
    assert torch.isfinite(x.grad).all()
    torch.manual_seed(0)
    model = upstream.build_model().to(dev)
    n = upstream.count_trainable(model)
    inp = torch.rand(4, 3, 256, 256, device=dev)
    out = model(inp)
    loss = upstream.label_smoothing_ce(0.1)(out, torch.tensor([0, 1, 0, 1], device=dev))
    loss.backward(); torch.cuda.synchronize()
    finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    # DWT path check: the HH band resized back to 256x256
    hh = model._preprocess_dwt(inp)
    free, total = torch.cuda.mem_get_info()
    return dict(torch=torch.__version__, cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                gpu_free_gib=free / GiB, gpu_total_gib=total / GiB, safe_trainable_params=n,
                logits_shape=list(out.shape), loss=float(loss), grads_finite=bool(finite),
                hh_shape=list(hh.shape))


def env_lock() -> dict:
    lock = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (ROOT / "env").mkdir(exist_ok=True)
    (ROOT / "env" / "requirements.lock").write_text(lock)
    check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,power.limit",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    import PIL
    from PIL import features
    return dict(python=sys.version.split()[0], platform=platform.platform(), pip_check=check.stdout.strip(),
                nvidia_smi=smi, pillow=PIL.__version__, libjpeg=features.version("jpg"),
                libjpeg_turbo=features.check_feature("libjpeg_turbo"),
                upstream_commit=SAFE_COMMIT, n_locked_packages=len(lock.splitlines()))


def main():
    t = time.time()
    rep = dict(when=time.strftime("%Y-%m-%d %H:%M:%S"), env=env_lock(), gpu=gpu_check(), disk=disk_plan())
    rep["seconds"] = time.time() - t
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "doctor.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
    assert rep["gpu"]["grads_finite"]
    assert rep["gpu"]["safe_trainable_params"] == 1438274, rep["gpu"]["safe_trainable_params"]
    if not rep["disk"]["ok"]:
        print("WARNING: free-space plan violates the 30 GiB reserve")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
