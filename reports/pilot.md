# Pilot report

_Generated 2026-12-13 23:30:28 by `make pilot`. Training data only; nothing here is a candidate._

## Official SAFE checkpoint (inference sanity check only)

- Status: **done**; file `third_party/SAFE/checkpoint/checkpoint-best.pth`, 5840638 bytes, SHA-256 `b3f5ecfb46a154ed553aaaf4bf3ba59182310726ddb0cbb1fe42bd0e22d2f20e`
- LFS pointer: False; load mode: weights_only=True; strict load: ok; shapes match: True
- 64 labeled validation images: mean score real 0.0427, generated 0.9551; AP 1.0000; acc@0.5 1.0000; class direction ok: True
- Wrapper vs direct upstream path max |Δscore|: 1.1705017917404414e-05
- Never used to initialise either student model and not an equal-budget baseline.

## Debug overfit (fixed centre crops, no augmentation)

- 64 train images, 60 steps: loss 0.7645 → 0.1987; decreased: True. Weights discarded.

## Paired augmentation checks (real train manifest)

- 192 samples over 3 microbatches × epochs [0, 1]: pre-mask identical A vs B: True; B equals pre-mask: True; A changed by mask: 105/192; epoch changes augmentation: True; eval tensors deterministic: True.

## Save / resume

- Real training path, train-only subset: uninterrupted vs resumed after epoch 1 — bitwise equal weights: True, max |Δparam| 0.0.

## Throughput and memory (FP32, PyTorch default TF32 settings for cuDNN convs)

- variant full, microbatch 32 × accum 4, workers 4: **162.4 images/s**, 0.788 s/update over 60 updates after 10 warm-up; peak allocated 2.79 GiB, reserved 6.27 GiB; GPU util mean 96.34545454545454%; max GPU memory used (all processes) 6985.0 MiB; LR [0.00032, 0.002208]; loss 0.7812 → 0.7869
- validation pass (1,600 images, batch 64): 4.9 s
- **Estimate for both 20-epoch runs: 1.46 h** (2*20*20000/ips + 40*val_pass + 40*3s checkpoint); data transfer and final evaluation excluded.
- variant no_mask, microbatch 32 × accum 4, workers 4: **161.0 images/s**, 0.795 s/update over 60 updates after 10 warm-up; peak allocated 2.80 GiB, reserved 6.29 GiB; GPU util mean 96.10810810810811%; max GPU memory used (all processes) 7001.0 MiB; LR [0.00032, 0.002208]; loss 0.7828 → 0.7542
- validation pass (1,600 images, batch 64): 4.9 s
- **Estimate for both 20-epoch runs: 1.47 h** (2*20*20000/ips + 40*val_pass + 40*3s checkpoint); data transfer and final evaluation excluded.

## Decision

PROCEED: GPU works, paired checks pass, resume reproduces uninterrupted training, budget recorded.
