#!/usr/bin/env bash
# Reproducible environment install (CUDA 12.6 wheels; the driver's CUDA 13.2 runs them).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel 'setuptools<81'
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
if [ -f env/requirements.lock ]; then
  python -m pip install -r <(grep -v -E '^(torch|torchvision|nvidia-|triton)' env/requirements.lock)
else
  python -m pip install 'numpy==1.26.4' 'timm==0.6.12' 'kornia==0.7.2' 'opencv-python-headless<4.12' PyWavelets \
    pytorch_wavelets Pillow scipy scikit-learn matplotlib pandas tensorboardX huggingface_hub pytest streamlit imagehash
fi
python -m pip check
PYTHONPATH=src python -m safe_oel.cli doctor
