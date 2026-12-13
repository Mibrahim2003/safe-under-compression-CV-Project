# SAFE under compression

**Question.** A SAFE detector learns from LSUN photographs and ProGAN images. Does hiding patches during training
(RandomMask) improve detection on generators it never saw? And how much changes when the very same files pass
through JPEG compression?

Team: Faisal Imran, Muhammad Ibrahim, Hamza Saeed. This is a small-scale reproduction of Li et al., KDD 2025. We
kept the official architecture, wavelet front end, transforms and recipe, and trained on 20,000 images on one
RTX A2000 GPU.

![SAFE under compression demo](reports/screenshot_demo.png)

*Local demo (`make demo`) with a FLUX.1-schnell image from DiTFake (Apache-2.0). Both models flag the original. After
one JPEG pass at quality 95 both call it real.*

## Measured findings (one seed pair, locked test, 30,400 scored rows)

1. **Masking did not help on original files.** We compared AP for A (with mask) and B (without), giving full − no_mask in percentage points (pp), with paired-bootstrap 95 % intervals:

   | Generator (500 real COCO + 500 generated each) | Δ AP (pp) | 95 % interval |
   |---|---:|---|
   | FLUX.1-schnell | −1.06 | [−1.57, −0.61] |
   | PixArt-Σ | −0.23 | [−0.52, −0.00] |
   | SD3-medium | −0.11 | [−0.49, +0.17] |
   | Unseen mean (unweighted) | −0.47 | [−0.69, −0.27] |

   Both models rank original files almost perfectly, with AP 0.988–0.999. The gaps are small, and with a single
   seed pair they do not show that masking hurts in general.
2. **One JPEG pass at Q95 breaks both detectors.** Unseen-generator AP falls by 40–50 pp, and accuracy at the frozen
   thresholds drops to 49.5–55.7 % on 1,000 images per generator. Generated images get scored as real.
   - A changes its decision on 469 of 1,000 FLUX images at Q95, and 412 of them are generated images moving to *real*.
   - Only 4 of 500 FLUX generated images stay correctly flagged by both models under every condition.
3. **Masking under compression points both ways.** On the unseen mean, A beats B at Q95 (+5.1 pp AP, [+3.4, +6.7]).
   B beats A at Q75 (−2.8 [−4.4, −1.1]) and at Q50 (−2.4 [−4.0, −0.9]). Both are near chance in accuracy at every
   quality, so we read this as instability rather than a robustness gain.

**A failure case** (shown above): FLUX `fake_2075`. Original scores are 0.9997 for A and 0.9996 for B. At Q95 they
are 0.033 for A and 0.020 for B, against thresholds of 0.493 and 0.557.

**Main limitation:** the unseen benchmarks pair COCO JPEG reals (about 640×427) with 1024² PNG fakes, so format and
compression history differ by label. There is also only one seed pair, and the masked model left its initial
plateau about three epochs later.

The full write-up is in [reports/report.md](reports/report.md), and the model card is in [MODEL_CARD.md](MODEL_CARD.md).

## Commands

```bash
source .venv/bin/activate         # or: bash scripts/install.sh
make doctor     # GPU, DWT forward/backward, env lock, free-space plan
make data       # resumable range-download, checksums, manifests, duplicate audit
make test       # offline FIXTURE tests (metrics, paired masking, JPEG, resume, app)
make pilot      # official-weight check, throughput, memory, time estimate
make train      # A then B, 20 epochs each (tmux: tmux new -d -s safe_train 'bash scripts/train_queue.sh')
make freeze     # epoch + threshold from validation only → runs/frozen.json (read-only)
make evaluate   # locked paired test, resumable, 30,400 rows
make latency    # batch-1 GPU latency
make report     # tables, bootstrap intervals, figures (no GPU needed)
make demo       # streamlit on http://127.0.0.1:8501 (local only)
```

If Make is unavailable, use `PYTHONPATH=src .venv/bin/python -m safe_oel.cli <doctor|data|test|pilot|train|freeze|evaluate|latency|report>`
and `.venv/bin/streamlit run app.py --server.address 127.0.0.1 --server.port 8501`.

To score one image with both frozen models under all four conditions (these match the locked table exactly), run
`PYTHONPATH=src .venv/bin/python -m safe_oel.cli score path/to/image.png`.

## Layout

| Path | What |
|---|---|
| `src/safe_oel/` | data acquisition, manifests and audit, paired transforms, SAFE adapter, training, freeze, evaluation, metrics, report, inference |
| `third_party/SAFE/` | official code pinned at `4e99872`, unmodified (Apache-2.0). Provenance is in `docs/upstream.md` |
| `configs/` | `base.json` and the single switch (`variant_full.json`, `variant_no_mask.json`) |
| `manifests/` | train, val and test CSVs with hashes, exclusions and the zero-overlap audit (private: contains paths) |
| `runs/` | checkpoints, metrics logs, `frozen.json`, `eval/predictions.csv` (private) |
| `reports/` | report, pilot, data audit, config diff, figures, tables |
| `notebooks/walkthrough.ipynb` | 10 numbered cells that read the saved artifacts |
| `docs/` | protocol, provenance, viva guide, slide outline, reproduce checklist |

## Credits

- SAFE: Li et al., *Improving Synthetic Image Detection Towards Generalization: An Image Transformation
  Perspective*, KDD 2025. Code: https://github.com/Ouxiang-Li/SAFE (Apache-2.0).
- CNNDetection data: Wang et al., *CNN-generated images are surprisingly easy to spot… for now*, CVPR 2020
  (`sywang/CNNDetection`, CC BY-NC-SA 4.0; includes LSUN images).
- DiTFake: `lioooox/DiTFake` (Apache-2.0); real images from MS-COCO val2014 (COCO terms).

Dataset images, manifests, checkpoints and logs are private and kept out of git. `scripts/make_public_safe.sh`
assembles a shareable folder of code and aggregate results, and it never publishes anything.
