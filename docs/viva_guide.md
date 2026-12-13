# Two-day viva guide — SAFE under compression

Team: Faisal Imran, Muhammad Ibrahim, Hamza Saeed. Measured results are in `reports/report.md` (section "Results");
this guide links concepts to code and lists the questions examiners are most likely to ask.

## Day 1 — what SAFE is and what we built (≈ 3 h)

### 1. The model in one breath
An image → 256×256 crop → **one-level DWT (bior1.3, symmetric)** → keep only the **HH (diagonal detail) band** of each
RGB channel → bilinear resize back to 256×256 → conv1 + max-pool → **two** ResNet-50 bottleneck stages → global
average pool → 2 logits. 1,438,274 trainable parameters (not a full ResNet-50: stages 3–4 are absent).
- Code: `third_party/SAFE/models/resnet.py:155` (`_preprocess_dwt`), `:197` (`forward`).
- We load it untouched through `src/safe_oel/upstream.py` (`build_model`), test: `tests/test_model.py`.
- Why HH? Generator upsampling leaves high-frequency artefacts; the HH band isolates them and discards most content.

### 2. SAFE's "image transformation perspective"
- Crop instead of resize (resizing destroys the high-frequency traces) → `RandomCrop(256, pad_if_needed)`/`CenterCrop`.
- Augment to avoid over-fitting to training-set colour/orientation: flip, rotation ±180°, colour jitter.
- **Patch masking (RandomMask)**: with p = 0.5 zero a random set of 16×16 cells covering U(0, 0.75) of the crop
  (`third_party/SAFE/data/datasets.py:54`). The paper argues it forces the detector to use evidence spread over the
  image. **This is the one switch we test** (A = with, B = without).

### 3. How we kept the comparison fair (the part examiners probe hardest)
| Control | Where |
|---|---|
| Same initial weights (one seed-42 state, checksum) | `src/safe_oel/train.py:124` `get_initial_state` |
| Same epoch order and same shared augmentation draws per image | `src/safe_oel/transforms.py:71` `PairedTrainTransform`, `src/safe_oel/dataset.py:81` |
| Mask randomness in its own isolated stream | `src/safe_oel/transforms.py:90` `apply_mask` |
| Proof: pre-mask tensors bit-identical A vs B | `reports/pilot.md` (192 samples), `tests/test_transforms.py` |
| Only the switch differs | `reports/config_diff.md`, `tests/test_model.py::test_variant_configs_differ_only_in_switch` |
| Same recipe as upstream (loss, AdamW groups, LR schedule) | `src/safe_oel/train.py:143`, upstream `utils.adjust_learning_rate` |
| Effective batch 128 via 32×4 accumulation; tail group of 32 | `src/safe_oel/dataset.py:104` `group_plan` |

### 4. Data (why each choice)
- Train: 2,500 per label × car/cat/chair/horse from the official ProGAN train archive (20,000). Selection by SHA-256
  rank, never file order (`src/safe_oel/acquire.py` `rank_key`).
- We did **not** download the 75 GB archive: the 7z stores the ZIP uncompressed, so we read its central directory and
  fetched only chosen files by HTTP range, CRC-checking each (`src/safe_oel/remote.py:171` `fetch_member`).
- Validation = official ProGAN val (4 classes, 1,600); test = independent ProGAN test (400) + DiTFake FLUX, PixArt-Σ,
  SD3 (1,000 each). De-duplication by bytes and decoded pixels; pHash near-duplicates inspected
  (`reports/data_audit.md`).
- **Shortcut warning** you must be able to explain: DiTFake real = COCO JPEG ~640×427, generated = 1024² PNG.

### 5. Selection and evaluation rules (decided before results)
- Epoch = best validation AP; threshold = best validation balanced accuracy (`src/safe_oel/metrics.py:42`).
- Test once: four conditions (original, Q95, Q75, Q50 JPEG of the full decoded image, then centre crop),
  identical tensor to both models (`src/safe_oel/evaluate.py:29`).
- Paired bootstrap: same resampled IDs for both models and all qualities (`src/safe_oel/report.py:70`).

## Day 2 — results, limits, demo (≈ 3 h)

1. Read `reports/report.md` Results and Limitations aloud once; every number there has a denominator.
2. Rehearse the demo twice (`make demo`, http://127.0.0.1:8501): upload, read crop, score vs threshold, "Compare"
   button, point at a threshold crossing; open the HH teaching view and say "input feature, not a tamper map".
3. Reproduce one score and one table with `docs/reproduce_checklist.md`.

### Likely questions and short answers
- *Is 0.95 a 95 % probability of being AI-made?* No. It is a softmax output ranked against a validation threshold;
  it is not calibrated for COCO/DiTFake.
- *Why AP and accuracy?* AP is threshold-free ranking quality; accuracy uses the frozen threshold and shows what a
  deployed decision would do. They can disagree when scores shift (e.g. under JPEG) while ranking survives.
- *Why not tune on the test set / pick the better epoch afterwards?* Selection was frozen in `runs/frozen.json`
  before scoring; anything else inflates results.
- *Why only one seed pair?* Compute budget. The bootstrap covers test-sample variation, **not** retraining variation.
- *Why did loss stay at ln 2 for ~8 epochs?* See report: an optimisation plateau with the unchanged upstream recipe
  at our reduced scale (3,140 updates vs ≈ 22,500 in the 4-class upstream setting); we changed nothing.
- *Can recompression "clean" an image?* No — it cannot undo earlier compression; COCO reals already carry JPEG history.
- *What would you do next?* More seeds; matched real sources (same-format reals); train-time JPEG augmentation as a
  separately pre-registered experiment.
