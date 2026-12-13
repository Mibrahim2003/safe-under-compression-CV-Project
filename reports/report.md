# SAFE under compression: does patch masking help on unseen generators, and what does JPEG do?

Faisal Imran, Muhammad Ibrahim, Hamza Saeed. A small-scale reproduction of Li et al., *Improving Synthetic Image
Detection Towards Generalization: An Image Transformation Perspective* (SAFE, KDD 2025). Every number below comes
from `runs/eval/predictions.csv` (30,400 rows), `runs/frozen.json` and the training logs. Run `make report` to
regenerate the tables and figures without retraining.

## 1. Question and design

**Question.** A SAFE detector learns from LSUN photographs and ProGAN images. Does hiding patches during training
(SAFE's RandomMask) improve detection of images from generators it never saw? And how much changes when the very
same files are JPEG-compressed?

**One controlled switch.** We trained two models with the official SAFE architecture, wavelet front end, transforms
and recipe, and they differ in exactly one place:

| | A · full | B · no_mask |
|---|---|---|
| Final training op | upstream `RandomMask(ratio=(0, 0.75), patch=16, p=0.5)` | identity |
| Everything else | identical: same initial weights (checksum `1395c27f…`), same epoch order, same per-image augmentation draws, same recipe | ← |

Before training we checked that the pre-mask tensors were bit-identical between A and B on 192 samples spanning
several batches, and that the mask changed 105 of them in A only (`reports/pilot.md`). The configuration diff
(`reports/config_diff.md`) shows that 39 of 43 fields are identical. The four that differ are the run ID, the
variant, and two hashes that cover the variant. The training code was byte-identical across both runs.

**Model.** This is the upstream `models.resnet.resnet50(num_classes=2)`. It applies a one-level DWT (bior1.3,
symmetric) and keeps the HH band of each channel, resized to 256². Two bottleneck stages follow, then a 2-way FC.
It has 1,438,274 trainable parameters, which we verified in code. It is not a full ResNet-50.

**Recipe (both runs).** The models were trained from scratch for 20 epochs on one RTX A2000 12 GB, in FP32.
- Loss: LabelSmoothingCE (0.1).
- Optimizer: AdamW (0.9, 0.999, eps 1e-8), with weight decay 0.01 and the upstream no-decay groups.
- Batch: an effective batch of 128 (microbatch 32 × 4 accumulation), giving 157 optimizer steps per epoch and 3,140 per run.
- Learning rate: peak 0.005, one warm-up epoch, then cosine decay to 1e-6.
- No mixup, CutMix, EMA, pretraining or JPEG augmentation.

The protocol was frozen in `docs/protocol.md` before training.

**Data (audited counts, `reports/data_audit.md`).**

| Split | Real | Generated | Source |
|---|---:|---:|---|
| Train | 10,000 LSUN | 10,000 ProGAN | official ProGAN train: car, cat, chair and horse, 2,500 per label per class |
| Validation | 800 | 800 | all official ProGAN val images for those four classes |
| ProGAN test | 400 | 400 | independent `progan_testset`, 100 per label per class |
| FLUX.1-schnell | 500 COCO | 500 | DiTFake test |
| PixArt-Σ-XL-2-1024-MS | 500 COCO | 500 | DiTFake test |
| SD3-medium | 500 COCO | 500 | DiTFake test |

How the data were selected and checked:
- **Selection.** Images were chosen by a SHA-256 rank with seed 42.
- **Overlap.** No images overlap across splits by raw bytes or by decoded pixels.
- **Near-duplicates.** We excluded two train LSUN images. One is the same photo as a ProGAN-test real and the other the same photo as a val real; we found both through pHash and confirmed them by inspection.
- **Prompt reuse.** 203 DiTFake candidates were skipped so that no prompt index is reused across generators.
- **Download.** We never downloaded the full 75 GB archive. The 7z volumes store the inner ZIP uncompressed, so we read its central directory over HTTP range requests and fetched only the selected members. Each member was checked against its CRC-32 and size, and the retained bytes were SHA-256 hashed.

**Shortcut warning.** On all three unseen benchmarks the real class is COCO JPEG at about 640×427, while the
generated class is lossless 1024×1024 PNG. Format, earlier compression and native resolution therefore all differ
by label. Any result on these benchmarks can partly reflect those differences rather than generator architecture.

**Selection rules (fixed before any test scoring).**
- For each run, take the epoch with the highest validation AP.
- At that epoch, take the threshold that maximises validation balanced accuracy.
- Use that threshold unchanged for every generator and JPEG quality.

| | selected epoch | val AP | threshold | val balanced acc. | checkpoint SHA-256 |
|---|---:|---:|---:|---:|---|
| A · full | 19 of 20 | 0.99967 | 0.4928 | 0.9938 | `a7cfc99e…` |
| B · no_mask | 18 of 20 | 0.99986 | 0.5572 | 0.9956 | `99526534…` |

**Locked test.** Each test image was scored once by both frozen models under four conditions:
- **Original:** the original bytes.
- **Q95, Q75, Q50:** the full-size decoded RGB was encoded once to JPEG at that quality with Pillow 12.3.0 (libjpeg-turbo, default settings), reopened, and then centre-cropped to 256.

Both models received the identical tensor. That gives 3,800 images × 4 conditions × 2 models = **30,400 rows**,
verified to have unique keys and identical ordered IDs. Uncertainty comes from 2,000 paired bootstrap draws (seed
2025), stratified by label. The same draws are reused for both models and every condition, and thresholds stay
fixed. The intervals cover test-sample variation only. They do **not** cover retraining variation, since we have
one seed pair.

## 2. Training

![learning curves](figures/learning_curves.png)

Both runs sat at chance (train loss ≈ ln 2, val AP ≈ 0.5) for several epochs:
- **B** left the plateau around epoch 7 and reached val AP 0.98 by epoch 10.
- **A** left the plateau around epoch 10 and reached 0.98 by epoch 13.

Both then rose to val AP ≥ 0.9997. We confirmed that labels and inputs were correct and changed nothing, as the
protocol requires. At the end of training, A's training loss is still higher (0.383 vs 0.335). Part of that is
expected, because A trains on masked inputs, but **A also had about three fewer post-plateau epochs**. This is a
confound we cannot remove with one seed pair (see §5).

Cost per run:
- Wall time: 2,676 s (A) and 2,669 s (B).
- Throughput: about 157 train images/s.
- Peak memory: 2.76 GiB allocated and 4.18 GiB reserved on the GPU.

At batch size 1 with the input already on the GPU and the DWT included, latency is:
- A: median 2.70 ms, p95 2.75 ms.
- B: median 2.71 ms, p95 2.81 ms.

CPU decode and transforms add about 2.25 ms per image (`reports/latency.json`).

## 3. Results

### 3.1 Primary comparison: original files, unseen generators (AP, full − no_mask)

| Generator | n (real / gen) | AP A · full | AP B · no_mask | Δ AP (pp) | 95 % paired bootstrap |
|---|---|---:|---:|---:|---|
| FLUX.1-schnell | 500 / 500 | 0.9883 | 0.9988 | **−1.06** | [−1.57, −0.61] |
| PixArt-Σ | 500 / 500 | 0.9966 | 0.9989 | **−0.23** | [−0.52, −0.00] |
| SD3-medium | 500 / 500 | 0.9964 | 0.9976 | −0.11 | [−0.49, +0.17] |
| *Unweighted mean of the 3 unseen* | | 0.9938 | 0.9984 | **−0.47** | [−0.69, −0.27] |
| ProGAN (seen family) | 400 / 400 | 0.9989 | 0.9996 | −0.07 | [−0.24, +0.05] |

**Masking did not improve unseen-generator detection in this reproduction.**
- B is slightly better on all three unseen generators.
- For FLUX and for the unweighted mean, the interval excludes zero.
- For PixArt-Σ the upper end touches zero.
- For SD3 the direction is uncertain.

The effects are small, at most about 1 pp of AP. Both models rank original files almost perfectly. These
differences are descriptive. They come from one seed pair and do not show that masking hurts in general.

**Accuracy at each model's frozen threshold** (original files):

| Generator | A acc. | B acc. | Δ (pp) [95 %] | A real FPR / gen FNR | B real FPR / gen FNR |
|---|---:|---:|---|---|---|
| FLUX.1-schnell | 95.0 % | 99.1 % | −4.1 [−5.5, −2.9] | 5.0 % / 5.0 % | 1.2 % / 0.6 % |
| PixArt-Σ | 97.8 % | 99.1 % | −1.3 [−2.3, −0.3] | 3.0 % / 1.4 % | 1.8 % / 0.0 % |
| SD3-medium | 97.6 % | 98.3 % | −0.7 [−1.9, +0.4] | 1.6 % / 3.2 % | 2.2 % / 1.2 % |
| ProGAN | 98.6 % | 99.3 % | −0.6 [−1.6, +0.4] | 1.0 % / 1.8 % | 1.0 % / 0.5 % |

At a fixed threshold of 0.5 (`metrics_long_threshold_0p5.csv`) the conclusions are the same. A scores 95.0 % on
FLUX and B scores 98.9 %.

### 3.2 JPEG re-compression

![AP vs JPEG](figures/ap_vs_jpeg.png)

| AP | Original | Q95 | Q75 | Q50 |
|---|---:|---:|---:|---:|
| A · unseen mean | 0.994 | 0.562 | 0.702 | 0.721 |
| B · unseen mean | 0.998 | 0.511 | 0.730 | 0.745 |
| A · ProGAN | 0.999 | 0.576 | 0.506 | 0.481 |
| B · ProGAN | 1.000 | 0.592 | 0.517 | 0.490 |

**One JPEG pass at quality 95 collapses both detectors.**
- **AP falls by 40.5–49.6 pp** on every unseen generator. Every 95 % interval for Q95 − original lies between −52 and −36 pp.
- **Accuracy at the frozen thresholds falls to 49.5–55.7 %**, close to chance.

The failure is one-sided, and the score histograms show it:

![scores](figures/score_hist.png)

- Generated images lose their high scores and pile up near 0, so they are called *real*. Generated-image FNR is 79–97 % at Q95 and 87–100 % at Q50.
- Real-image FPR stays at 0–15 %.
- From original to Q50, A changes its decision on 463 of 1,000 FLUX images. 438 of those changes go from correct to wrong, and 458 are generated images moving to *real* (`reports/tables/flips.csv`).
- Only 4 FLUX, 11 PixArt-Σ, 6 SD3 and **0 ProGAN** generated images stay correctly flagged by both models under all four conditions.

On the unseen generators, **AP is not monotone in quality**. It is lowest at Q95 and partly recovers at Q75/Q50
(about 0.70–0.75), while accuracy stays near 50 %. So some ranking information survives at lower qualities, but the
frozen thresholds no longer separate the classes. On ProGAN, where both labels are PNG, AP falls steadily to chance
(0.48–0.49 at Q50).

We do not know the mechanism. The real COCO images were already JPEGs, so re-encoding them is a *second*
compression, while each generated PNG gets its *first*. The partial recovery may reflect that difference in
compression history rather than generator traces. We report it as observed and do not claim to explain it.

### 3.3 Masking under compression (full − no_mask, AP pp, paired bootstrap)

![forest](figures/forest_ap_diff.png)

| | Q95 | Q75 | Q50 |
|---|---|---|---|
| FLUX.1-schnell | +4.77 [+1.77, +7.28] | −2.22 [−5.08, +0.53] | −2.69 [−5.60, −0.01] |
| PixArt-Σ | +7.96 [+4.91, +10.90] | −3.39 [−6.13, −0.62] | −3.63 [−6.19, −1.28] |
| SD3-medium | +2.68 [−0.33, +5.56] | −2.71 [−5.74, +0.23] | −0.77 [−3.65, +1.88] |
| Unseen mean | **+5.13 [+3.41, +6.74]** | **−2.77 [−4.40, −1.10]** | **−2.36 [−3.97, −0.92]** |
| ProGAN | −1.62 [−5.07, +2.07] | −1.14 [−3.97, +1.71] | −0.86 [−3.26, +1.56] |

The direction changes with quality:
- At Q95, A ranks better than B.
- At Q75 and Q50, B ranks better.
- On ProGAN, every interval spans zero.

All of these differences compare two detectors that are near chance in accuracy. We read them as instability
under compression, not as robustness gained from masking.

### 3.4 One failure case and one stable case

![demo: one compression failure](screenshot_demo.png)

*Demo screenshot, FLUX.1-schnell generated image `fake_2075` (DiTFake, Apache-2.0).*
- **Original:** A scores 0.9997 and B scores 0.9996, so both correctly say *generated*.
- **Q95:** A drops to 0.033 and B to 0.020, so both say *real*.
- **Q75 and Q50:** scores stay below 0.006.

The same eight scores appear in the CLI, the locked evaluation table and the demo, and we checked that they match
exactly. A stable counter-example is `fake_1256` (FLUX, a pizza). A stays at 0.993 or above and B at 0.933 or above
under all four conditions (`reports/screenshot_demo_stable.png`).

## 4. Official checkpoint sanity check (not a baseline)

The released `checkpoint-best.pth` (SHA-256 `b3f5ecfb…`) loads strictly with `weights_only=True`. On 64 ProGAN
validation images, it gives:
- AP 1.0;
- mean score 0.043 for real images and 0.955 for generated ones;
- a maximum wrapper-vs-direct difference of 1.2e-5.

It was used only to check our wrapper. It never initialised either student model and is not compared with them.

## 5. Limitations and what we do not claim

- **One seed pair.** The intervals cover test sampling only. A different seed could change who wins on original
  files. The ≈1 pp gaps are within the range where retraining variation is plausible.
- **A learned later.** Masking delayed the escape from the initial plateau by about three epochs. That left A with
  less post-plateau training under the same 20-epoch budget. The upstream setting uses far more updates. We cannot
  separate "masking hurts generalisation" from "masking needs a longer schedule at this scale".
- **Benchmark confounds.** Unseen-benchmark reals are COCO JPEGs and fakes are 1024² PNGs. The real source also
  shifts from LSUN to COCO. Changes across benchmarks cannot be attributed to generator architecture alone.
- **Recompression cannot undo history.** COCO reals already carry JPEG artefacts before our re-encoding.
- **Scores are not probabilities.** A score of 0.90 does not mean a 90 % chance of AI origin. Neither model is
  calibrated on COCO/DiTFake.
- We make no claim of universal detection, image authenticity or event verification.

## 6. Deviations from the brief (all logged in `STATUS.md` and `docs/upstream.md`)

1. **Software versions.** We used Python 3.10.12 with torch 2.8.0+cu126 / torchvision 0.23.0, where upstream used
   Python 3.9 with torch 2.2.1 / 0.17.1. The DWT, loss, optimizer and parameter count were all tested.
2. **Partial archive access.** The 75 GB train archive was read through HTTP ranges rather than extracted,
   because 156 GiB was free, not 213 GiB. The whole-archive CRC therefore could not be checked. Instead, every
   retained member was verified against its own CRC-32 and size, and its bytes were SHA-256 hashed.
3. **Two near-duplicates excluded.** Two train images that near-duplicate validation/test images were removed by
   hand, then backfilled from the same stratum.
4. **Determinism settings.** Deterministic algorithms ran with `warn_only=True`, and cuDNN keeps the PyTorch default
   TF32 for convolutions. Both runs used identical settings.
5. **Batch size during training vs. freezing.** Validation scores during training used batch 64. At freeze time
   they were re-scored at batch 1, with a maximum difference of 3.3e-5. Selection used the batch-64 log, and the
   threshold used batch-1 scores, which is the inference path.
6. **Report reader fix.** The report reader now parses floats with `float_precision="round_trip"`. Our CLI
   parity check exposed an 1e-17 parsing difference. The bootstrap table did not change.

## 7. Reproduce

```bash
make doctor && make test        # environment + offline fixture tests
make report                      # tables/figures from saved predictions (no GPU)
make demo                        # http://127.0.0.1:8501
PYTHONPATH=src .venv/bin/python -m safe_oel.cli score <image>   # same scores as the locked table
```

Full pipeline: `make data → make pilot → make train → make freeze → make evaluate → make latency → make report`.

## References

- Li, O., et al. *Improving Synthetic Image Detection Towards Generalization: An Image Transformation Perspective.*
  KDD 2025. arXiv:2408.06741. Code: github.com/Ouxiang-Li/SAFE (Apache-2.0, commit 4e99872).
- Wang, S.-Y., et al. *CNN-generated images are surprisingly easy to spot… for now.* CVPR 2020 (CNNDetection data,
  CC BY-NC-SA 4.0; contains LSUN images).
- DiTFake test set (lioooox/DiTFake, Apache-2.0), with real images from MS-COCO val2014.
