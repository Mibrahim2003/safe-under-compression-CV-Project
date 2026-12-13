# Model card: SAFE students A · full and B · no_mask

## Overview
- **Architecture:** the official SAFE `models.resnet.resnet50(num_classes=2)` at commit `4e99872`.
  - It applies a one-level DWT (bior1.3, symmetric) and keeps the HH band of each RGB channel, resized to 256².
  - Two bottleneck stages and a 2-way FC follow.
  - It has 1,438,274 trainable parameters.
- **Output:** two logits. The score is softmax[:, 1], meaning "generated".
- **Variants** differ only in the final training op:
  - A uses upstream RandomMask (p 0.5, 16 px patches, ratio U(0, 0.75)).
  - B uses identity.
- **Weights:** `runs/A_full/best_weights.pt` (SHA-256 `a7cfc99e39e28850cc81f5c4ea8606e691d35a2c8115cb689b7c01c44717d4a3`,
  epoch 19 of 20) and `runs/B_no_mask/best_weights.pt` (`99526534697932c21c8f772c50797e7d1721c87521f45fd4a36dc3947e49e11f`,
  epoch 18 of 20). Both are private and read-only.
- **Frozen thresholds:** A 0.4928, B 0.5572. Each was chosen by validation balanced accuracy and is used unchanged
  everywhere (`runs/frozen.json`).

## Training data
- 10,000 LSUN reals and 10,000 ProGAN images from the official CNNDetection ProGAN train split.
- Classes car, cat, chair and horse, with 2,500 images per label per class.
- All images are 256² PNG.
- Training ran from scratch for 20 epochs, with an effective batch of 128 and AdamW at a peak LR of 0.005 (cosine
  schedule).

## Intended use
Teaching and research on how training transforms and JPEG re-compression affect a synthetic-image detector. It runs
locally only.

## Not intended for
Deciding whether a real-world image is authentic, content moderation, evidence, or verifying events or people.
**The score is not a probability of AI origin.**

## Evaluation (locked test, original files; AP / accuracy at frozen threshold)

| | n | A · full | B · no_mask |
|---|---|---|---|
| ProGAN test (seen family) | 800 | 0.9989 / 98.6 % | 0.9996 / 99.3 % |
| FLUX.1-schnell vs COCO | 1,000 | 0.9883 / 95.0 % | 0.9988 / 99.1 % |
| PixArt-Σ vs COCO | 1,000 | 0.9966 / 97.8 % | 0.9989 / 99.1 % |
| SD3-medium vs COCO | 1,000 | 0.9964 / 97.6 % | 0.9976 / 98.3 % |

**Under JPEG** (encoded once from the full decoded image, then centre-cropped), unseen-generator AP falls to:
- 0.51–0.59 at Q95;
- 0.70–0.75 at Q75 and Q50.

Accuracy at the frozen thresholds is 49.5–56.4 % at every quality. Most generated images get called real.

Full tables and intervals are in `reports/report.md` and `reports/tables/`.

## Known limitations and risks
- **Recompression.** Even Q95 recompression defeats both models. Any image that has been shared online is likely to
  have been recompressed.
- **Benchmark shortcuts.** COCO reals are JPEG at about 640×427 and DiTFake fakes are 1024² PNG. High scores on
  originals may partly reflect format and compression history.
- **Training coverage.** The training data covers four LSUN categories and one GAN, and there is one training seed
  per variant.
- **Input handling.** Only the 256×256 centre crop is inspected, and images smaller than 256 are zero-padded. The
  demo flags these.

## Latency
On an RTX A2000 at batch size 1, with the input already on the GPU and the DWT included:
- A: median 2.70 ms, p95 2.75 ms.
- B: median 2.71 ms, p95 2.81 ms.

CPU decoding and transforms take about 2.25 ms per image.
