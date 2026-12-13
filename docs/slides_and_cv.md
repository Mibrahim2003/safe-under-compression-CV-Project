# Eight-slide outline

1. **Question.** Does SAFE's patch masking help a detector trained on LSUN/ProGAN recognise unseen generators, and
   what does one JPEG pass do? (Team, paper credit.)
2. **SAFE in one picture.** 256 crop → DWT HH band → two ResNet stages → 2 logits, 1.44 M params. Augmentations,
   with RandomMask as the one switch. Use `notebooks/walkthrough.ipynb` cells 3–5 for the crop, mask and HH map.
3. **Fair comparison.**
   - Same initial weights, same epoch order and the same augmentation per image. The mask runs in its own RNG.
   - Pre-mask tensors are bit-identical (192 checked). Configs differ only in the switch.
   - Selection was frozen on validation before the test.
4. **Data.**
   - 20,000 train images (2,500 per label × 4 classes), 1,600 val and 3,800 test.
   - We range-downloaded about 2 GB instead of 75 GB.
   - Zero overlap across splits. Shortcut flag: COCO JPEG reals vs PNG fakes.
5. **Training.** Learning curves: both runs sat at a chance plateau, B left it about 3 epochs earlier, and both ended
   with val AP ≥ 0.9997. Each run took about 44.5 min and peaked at 2.8 GiB allocated VRAM.
6. **Primary result.** Forest plot, original panel. Δ AP (full − no_mask) is −1.06 for FLUX, −0.23 for PixArt-Σ and
   −0.11 pp for SD3, with an unweighted mean of −0.47 [−0.69, −0.27]. Masking did not help here.
7. **Compression.**
   - AP-vs-JPEG plus histograms: Q95 drops AP by 40–50 pp and accuracy to about 50 %. Generated images are called real.
   - The masking effect flips sign across qualities.
   - Live demo or screenshot: the `fake_2075` failure and the `fake_1256` stable case.
8. **Limits and next steps.** One seed pair; the format/resolution confound; A's later convergence; scores are not
   probabilities. Next: more seeds, matched-format reals, and a separately pre-registered run with JPEG augmentation.

# CV bullet (one, grounded in measurements)

- Reproduced the SAFE synthetic-image detector (KDD 2025) as a controlled two-run ablation on 20,000 images. The
  paired evaluation covered 30,400 predictions with bootstrap intervals and found that patch masking did not improve
  unseen-generator AP (−0.47 pp, 95 % CI [−0.69, −0.27]). A single JPEG-Q95 pass cut AP by 40–50 pp. Includes a
  local Streamlit demo with exact CLI/UI score parity.
