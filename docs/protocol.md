# Frozen experimental protocol (written before training)

_Written 2026-12-13, before any training or scoring. Changing anything here after run A starts invalidates the pair:
both runs must then be redone under the new settings._

## Question
When a detector learns from LSUN photographs and ProGAN images, does hiding patches during training improve detection
on unseen generators? And how much does that change when the very same files pass through JPEG compression?

## Data (see `manifests/`, `manifests/audit.json`)
- Labels: real = 0, generated = 1. Sampling is without replacement. Within each stratum, candidates are ranked by
  SHA-256(`"42|{source}|{split}|{relative member path}"`). Ranks are stored in the manifests.
- **Train**: 10,000 LSUN + 10,000 ProGAN from `progan_train.zip`, classes car/cat/chair/horse, exactly 2,500 per label
  per class.
- **Validation**: every eligible image of those four classes in the official `progan_val.zip`.
- **Test**: the independent `progan_testset.zip` (ProGAN portion, up to 100 per label per class, a common quota across
  the 8 strata). DiTFake FLUX.1-schnell, PixArt-Sigma-XL-2-1024-MS and stable-diffusion-3-medium-diffusers: 500 real
  COCO + 500 generated each, from each generator's own folders. Generated images are restricted to prompt indices
  (`fake_NNNN`) not used by an earlier generator in this fixed order, so no prompt is shared across generator groups.
  DiTFake real/fake files have no documented pairing, so the bootstrap stratifies by label rather than resampling pairs.
- Precedence for de-duplication: validation, then test, then train. Duplicates are found by raw-byte SHA-256 and by
  SHA-256 of decoded RGB pixels plus dimensions. Perceptual-hash near-duplicates are reported, not deleted.
- Before freezing, test data is inspected only for integrity and composition.

## Models and training (identical except the switch)
- Upstream SAFE `resnet50(pretrained=False, num_classes=2)`, one shared seed-42 initial state (checksum in
  `runs/init_seed42.pt`), fresh optimizer per run.
- Train transform (upstream): RandomCrop 256 with pad_if_needed → HFlip 0.5 → RandomRotation(180) →
  ColorJitter(0.5, 0.5, 0.5) → ToTensor → **[A: RandomMask(U(0, 0.75), 16 px, p 0.5) | B: identity]**.
- Eval transform: CenterCrop 256 → ToTensor, with no randomness or mask.
- Loss: LabelSmoothingCrossEntropy(0.1). Optimizer: AdamW (0.9, 0.999), eps 1e-8, weight decay 0.01 with upstream
  no-decay groups.
- Effective batch 128 (32 × 4). Peak LR 0.005. One warm-up epoch, then cosine to 1e-6, set at the start of each
  update. 20 epochs, no early stopping.
- No mixup, CutMix, EMA, pretraining, TTA or JPEG augmentation. FP32 (PyTorch defaults, which allow TF32 in cuDNN
  convolutions on Ampere, same as upstream). Same precision in A and B.
- Pairing: epoch permutations and shared augmentations are seeded from (42, epoch, image_id). The mask has its own
  stream inside an isolated RNG context.

## Selection (before any test result)
- Per run: the epoch with the highest validation AP. Exact ties go to the earlier epoch.
- For that checkpoint only, the threshold that maximises validation balanced accuracy. Candidates are all unique
  scores, the all-negative endpoint and 0.5. Ties go to the threshold closest to 0.5, then the lower one. Predict
  generated iff score ≥ threshold.
- The thresholds are used unchanged for every generator and quality. Fixed-0.5 results are reported separately as a
  sensitivity check.
- Stored in `runs/frozen.json` (read-only) together with the checkpoint SHA-256 and the test-manifest SHA-256.

## Locked evaluation (run once)
- Conditions: Original (the original bytes decoded directly), plus Q95, Q75 and Q50. Each JPEG condition starts
  from the decoded full-size RGB: one in-memory Pillow JPEG encode at quality q with Pillow defaults, reopen, convert
  RGB, then CenterCrop 256. No cascades, and never compress only the crop.
- Both models receive the identical tensor. Batch size 1, eval mode, inference_mode.
- Output: long table `runs/eval/predictions.csv`, expected rows = manifest size × 4 conditions × 2 models.
- Metrics per model × generator × condition: counts, confusion matrix (rows true, columns predicted, [real,
  generated]), accuracy, AP (sklearn, continuous scores), real FPR, generated FNR.
- **Primary**: AP(full) − AP(no_mask) on original files for each unseen generator, with their unweighted mean as a
  descriptive summary. Secondary: accuracy, per-quality changes metric(Q) − metric(original), threshold crossings by
  original correctness, and ProGAN.
- Uncertainty: 2,000 bootstrap draws per generator, seed 2025, stratified by true label at the observed stratum sizes.
  The same draw IDs are reused for both models and every quality, with thresholds fixed. 2.5th and 97.5th percentiles
  are reported. This is one seed pair, so the intervals say nothing about retraining variability. All comparisons
  are descriptive.

## Interpretation rules
- An interval that spans zero means the direction is uncertain on this sample. A small or uncertain difference is not
  called a win.
- The real source changes from LSUN to COCO, and format, resolution, content and compression history can differ by
  label. A change across benchmarks can't be put down to generator architecture alone.
- Recompression can't undo earlier compression history.
- Claims of universal detection, image authenticity or event verification are out of scope.
