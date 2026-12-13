# Data audit

_Generated from manifests/audit.json, build_summary.json and exclusions.csv._

## Audited counts

| split | stratum | n |
|---|---|---|
| val | progan/car/0 | 200 |
| val | progan/car/1 | 200 |
| val | progan/cat/0 | 200 |
| val | progan/cat/1 | 200 |
| val | progan/chair/0 | 200 |
| val | progan/chair/1 | 200 |
| val | progan/horse/0 | 200 |
| val | progan/horse/1 | 200 |
| test | FLUX.1-schnell/coco/0 | 500 |
| test | FLUX.1-schnell/generated/1 | 500 |
| test | PixArt-Sigma-XL-2-1024-MS/coco/0 | 500 |
| test | PixArt-Sigma-XL-2-1024-MS/generated/1 | 500 |
| test | progan/car/0 | 100 |
| test | progan/car/1 | 100 |
| test | progan/cat/0 | 100 |
| test | progan/cat/1 | 100 |
| test | progan/chair/0 | 100 |
| test | progan/chair/1 | 100 |
| test | progan/horse/0 | 100 |
| test | progan/horse/1 | 100 |
| test | stable-diffusion-3-medium-diffusers/coco/0 | 500 |
| test | stable-diffusion-3-medium-diffusers/generated/1 | 500 |
| train | progan/car/0 | 2500 |
| train | progan/car/1 | 2500 |
| train | progan/cat/0 | 2500 |
| train | progan/cat/1 | 2500 |
| train | progan/chair/0 | 2500 |
| train | progan/chair/1 | 2500 |
| train | progan/horse/0 | 2500 |
| train | progan/horse/1 | 2500 |

## Integrity

- Hard assertions passed: exact train counts, test balance per generator, unique image IDs and comparison keys, label mapping (real = 0 for LSUN/COCO, generated = 1), **zero cross-split overlap** by raw bytes and decoded RGB pixels, 25400 retained files re-hashed.
- Exclusions (205): prompt_index_used_by: 203, manual: 2.
  No file failed strict decoding; no byte- or pixel-identical duplicates were found.
- `prompt_index_used_by`: a generated DiTFake candidate whose prompt index (`fake_NNNN`) had already been retained for an earlier generator was skipped and backfilled, so no prompt is shared across generator groups.
- `manual`: two train LSUN images removed after inspecting perceptual-hash near-duplicates (manifests/manual_exclusions.csv): one is the same photograph as a ProGAN-test real image (pHash distance 0), the other the same underlying photograph as a validation image with different caption overlays (distance 8). Both were backfilled from the next-ranked train candidates of the same stratum before any training.
- Cross-split pHash pairs within 4 bits after the rebuild: 0. Pairs at 6–8 bits were inspected visually (17 remaining) and are different pictures with similar composition (e.g. product shots of chairs on white backgrounds); they are kept and listed here as unresolved similarities.
- Manifest SHA-256: train `9f2f1e023c5b56e0963f21ae54c4950f45b03e7488d726df1fac7bb06aa45990`, val `d0e2cd6c31ee40974bd4422cfde8ca799d5081ed9c3bf37e512f7cf059999642`, test `43f6ed87e2230f7e2459101af8026802e8d065fef7a65ad381fbdb9ab1368bb2`

## Composition and shortcut audit

| split · group · source · label | n | formats | top dims | distinct dims | crop padding | median 8×8 blockiness |
|---|---|---|---|---|---|---|
| train · progan · lsun · label0 | 10000 | {'PNG': 10000} | 256x256 (10000) | 1 | 0 (0.0%) | 1.008 |
| train · progan · progan · label1 | 10000 | {'PNG': 10000} | 256x256 (10000) | 1 | 0 (0.0%) | 1.015 |
| val · progan · lsun · label0 | 800 | {'PNG': 800} | 256x256 (800) | 1 | 0 (0.0%) | 1.003 |
| val · progan · progan · label1 | 800 | {'PNG': 800} | 256x256 (800) | 1 | 0 (0.0%) | 1.013 |
| test · FLUX.1-schnell · FLUX.1-schnell · label1 | 500 | {'PNG': 500} | 1024x1024 (500) | 1 | 0 (0.0%) | 0.983 |
| test · FLUX.1-schnell · coco · label0 | 500 | {'JPEG': 500} | 640x480 (95), 640x427 (63) | 137 | 1 (0.2%) | 1.016 |
| test · PixArt-Sigma-XL-2-1024-MS · PixArt-Sigma-XL-2-1024-MS · label1 | 500 | {'PNG': 500} | 1024x1024 (500) | 1 | 0 (0.0%) | 0.992 |
| test · PixArt-Sigma-XL-2-1024-MS · coco · label0 | 500 | {'JPEG': 500} | 640x480 (103), 640x427 (64) | 123 | 4 (0.8%) | 1.011 |
| test · progan · lsun · label0 | 400 | {'PNG': 400} | 256x256 (400) | 1 | 0 (0.0%) | 1.009 |
| test · progan · progan · label1 | 400 | {'PNG': 400} | 256x256 (400) | 1 | 0 (0.0%) | 1.015 |
| test · stable-diffusion-3-medium-diffusers · coco · label0 | 500 | {'JPEG': 500} | 640x480 (98), 640x427 (60) | 130 | 1 (0.2%) | 1.015 |
| test · stable-diffusion-3-medium-diffusers · stable-diffusion-3-medium-diffusers · label1 | 500 | {'PNG': 500} | 1024x1024 (500) | 1 | 0 (0.0%) | 0.998 |

### Flags

- test/FLUX.1-schnell: file format differs by label (real ['JPEG'] vs generated ['PNG'])
- test/FLUX.1-schnell: median short side differs by label (real 427 vs generated 1024)
- test/PixArt-Sigma-XL-2-1024-MS: file format differs by label (real ['JPEG'] vs generated ['PNG'])
- test/PixArt-Sigma-XL-2-1024-MS: median short side differs by label (real 428 vs generated 1024)
- test/stable-diffusion-3-medium-diffusers: file format differs by label (real ['JPEG'] vs generated ['PNG'])
- test/stable-diffusion-3-medium-diffusers: median short side differs by label (real 427 vs generated 1024)

**Interpretation.** In all three unseen benchmarks the real class is COCO JPEG at roughly 640×427, and the generated class is lossless 1024×1024 PNG. So file format, prior JPEG history and native resolution (hence the scale of content in the 256×256 centre crop) all differ by label. A detector can separate these classes using cues unrelated to generator architecture. Re-compressing both classes to the same JPEG quality removes the *format* difference but not the earlier compression of the real images. Train/val/ProGAN-test images are all 256×256 PNG for both labels. The blockiness statistic (gradient energy on 8-px boundaries ÷ elsewhere, 200 images per group) is a weak indicator and is reported for completeness only.

Test data were inspected only for integrity and composition before freezing; no test image was scored.
