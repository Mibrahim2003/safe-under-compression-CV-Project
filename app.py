"""SAFE under compression: local Streamlit demo (127.0.0.1 only, no cloud calls).

Launch:  streamlit run app.py --server.address 127.0.0.1 --server.port 8501
Uploads are decoded in memory and never written to disk or logged.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFile

from safe_oel import upstream  # noqa: F401  (loads upstream, then strict PIL is restored)
from safe_oel.inference import CONDITIONS, eval_tensor, hh_map, load_frozen, scores_for_tensor
from safe_oel.transforms import center_crop_box, condition_image, needs_padding

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 40_000_000
MAX_BYTES = 20 * 1024 * 1024
MIN_SIDE = 32
ALLOWED = ["png", "jpg", "jpeg", "webp", "bmp"]
LABEL = {"full": "A · full (trained with patch masking)", "no_mask": "B · no_mask (trained without masking)"}
COLOR = {"full": "#257de0", "no_mask": "#f47230"}
MARK = {"full": "o", "no_mask": "s"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(page_title="SAFE under compression", layout="wide")
st.title("SAFE under compression")
st.caption("Two SAFE detectors trained on LSUN vs ProGAN (with and without patch masking) score one image "
           "before and after JPEG re-compression. A local teaching demo, not an authenticity verdict.")


@st.cache_resource
def get_models():
    fixture = os.environ.get("SAFE_DEMO_FIXTURE") == "1"
    if fixture:  # UI development only: untrained shared initial state, clearly labelled
        blob = torch.load(ROOT / "runs" / "init_seed42.pt", map_location="cpu", weights_only=True)
        models = {}
        for m in ("full", "no_mask"):
            net = upstream.build_model(); net.load_state_dict(blob["state_dict"]); net.to(DEVICE).eval()
            models[m] = dict(model=net, threshold=0.5, checkpoint_hash="FIXTURE-untrained", epoch=None)
        return models, True
    return load_frozen(DEVICE), False


def decode_upload(data: bytes):
    if len(data) > MAX_BYTES:
        raise ValueError(f"File is {len(data) / 1e6:.1f} MB; the limit is {MAX_BYTES / 1e6:.0f} MB.")
    with Image.open(io.BytesIO(data)) as im:
        fmt = im.format
        im.load()  # strict: truncated files raise
        w, h = im.size
        if min(w, h) < MIN_SIDE:
            raise ValueError(f"Image is {w}×{h}; at least {MIN_SIDE} px per side is required.")
        return im.convert("RGB"), fmt


def outlined(img: Image.Image) -> Image.Image:
    w, h = img.size
    l, t, r, b = center_crop_box(w, h)
    show = img.copy()
    scale = max(1, round(max(w, h) / 600))
    ImageDraw.Draw(show).rectangle([max(l, 0), max(t, 0), min(r, w) - 1, min(b, h) - 1], outline=(255, 64, 64), width=2 * scale)
    return show


def crop_view(x: torch.Tensor) -> Image.Image:
    return Image.fromarray((x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))


def compare_chart(rows, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    for ax, m in zip(axes, models):
        s = [next(r["score"] for r in rows if r["model"] == m and r["condition"] == c) for c in CONDITIONS]
        ax.plot(range(4), s, color=COLOR[m], marker=MARK[m], lw=2, ms=7)
        ax.axhline(models[m]["threshold"], color="#191919", lw=1, ls=":")
        ax.annotate(f"threshold {models[m]['threshold']:.3f}", (3.1, models[m]["threshold"]), xytext=(0, 4),
                    textcoords="offset points", ha="right", fontsize=7, color="#666666")
        for i, v in enumerate(s):
            ax.annotate(f"{v:.3f}", (i, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
        ax.set_xticks(range(4), ["Original", "Q95", "Q75", "Q50"]); ax.set_ylim(-0.03, 1.1)
        ax.set_title(LABEL[m], loc="left", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
    axes[0].set_ylabel("generated-image score")
    fig.tight_layout()
    return fig


try:
    models, fixture_mode = get_models()
except FileNotFoundError:
    st.error("Frozen models not found (`runs/frozen.json`). Finish `make train` and `make freeze`, "
             "or set SAFE_DEMO_FIXTURE=1 for an untrained UI preview.")
    st.stop()
except Exception as e:
    st.error(f"Could not load the frozen models: {e}")
    st.stop()

if fixture_mode:
    st.warning("FIXTURE MODE: untrained weights. Scores are meaningless and only exercise the interface.")

with st.sidebar:
    st.subheader("Models")
    for m, info in models.items():
        st.markdown(f"**{LABEL[m]}**  \nepoch {str(info['epoch'] + 1) + ' of 20' if info['epoch'] is not None else '–'} · "
                    f"threshold `{info['threshold']:.4f}`  \n`{info['checkpoint_hash'][:16]}…`")
    st.markdown("---")
    st.markdown("**Read the score carefully.** A score is a model output ranked against a validation threshold, not a "
                "probability that the image was made by AI. Both detectors learned from 20,000 LSUN/ProGAN images, so "
                "they can be confidently wrong on other generators, cameras or edits, and re-compression can move "
                "scores across the threshold.")

up = st.file_uploader("Image (PNG, JPEG, WebP or BMP; ≤ 20 MB). Decoded in memory and never saved.", type=ALLOWED)
if up is None:
    st.info("Upload an image to start.")
    st.stop()

try:
    img, fmt = decode_upload(up.getvalue())
except Exception as e:
    st.error(f"This file could not be used: {e}")
    st.stop()

w, h = img.size
x = eval_tensor(img)
s = scores_for_tensor(models, x, DEVICE)
c1, c2, c3 = st.columns([1.3, 1, 1.2])
with c1:
    st.image(outlined(img), caption=f"Source {w}×{h} {fmt}. Red box = the 256×256 centre crop.", use_container_width=True)
with c2:
    st.image(crop_view(x), caption="Exact crop the detector sees", use_container_width=True)
    if needs_padding(w, h):
        st.warning("This image is smaller than 256 px on one side, so the crop is zero-padded (upstream behaviour). "
                   "Scores on padded inputs are less reliable.")
with c3:
    for m in models:
        sc, t = float(s[m][0]), models[m]["threshold"]
        verdict = "generated" if sc >= t else "real"
        st.markdown(f"**{LABEL[m]}**  \n### {verdict}\nscore `{sc:.4f}` · frozen threshold `{t:.4f}`")

if st.button("Compare Original, Q95, Q75 and Q50"):
    rows = []
    for c in CONDITIONS:
        xc = eval_tensor(condition_image(img, c))
        sc = scores_for_tensor(models, xc, DEVICE)
        for m in models:
            rows.append(dict(condition=c, model=m, score=float(sc[m][0]), threshold=models[m]["threshold"],
                             prediction=int(float(sc[m][0]) >= models[m]["threshold"])))
    st.pyplot(compare_chart(rows, models))
    crossings = [m for m in models if len({r["prediction"] for r in rows if r["model"] == m}) > 1]
    if crossings:
        st.markdown("**Threshold crossing:** " + ", ".join(LABEL[m] for m in crossings) +
                    " changes its decision under re-compression. That's worth noting whether or not either decision is "
                    "correct.")
    else:
        st.markdown("No decision changes across these qualities for either model (a stable example).")
    st.dataframe(rows, use_container_width=True)

with st.expander("Teaching view: the HH wavelet detail map (input feature)"):
    hh = hh_map(models["full"]["model"], x).abs().mean(0).numpy()
    disp = hh / (np.percentile(hh, 99.5) + 1e-8)
    st.image(np.clip(disp, 0, 1), caption="|HH| detail band from the model's own DWT (bior1.3), averaged over RGB and "
             "display-scaled to the 99.5th percentile. This is what the network receives, not a map of tampering.",
             clamp=True, width=384)
