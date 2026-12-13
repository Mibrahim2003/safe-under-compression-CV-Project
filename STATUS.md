# STATUS — SAFE under compression

_Read this first on every restart. Updated by the implementing agent._

## Current stage
**Complete (2026-12-14 ~01:30).** All stages done and checked: doctor, data, test, pilot, train, freeze, evaluate,
latency, report, demo. The only remaining work belongs to the team: a separate rehearsal session (docs/viva_guide.md,
docs/reproduce_checklist.md).

## Completed checks
- 2026-12-13 21:53 Machine recheck: Pop!_OS, Python 3.10.12, RTX A2000 12 GB (driver 595.84, CUDA 13.2), 31 GiB RAM,
  **156 GiB free** on / (snapshot said 213 GiB), 7z 16.02, tmux, make, git present.
- Upstream SAFE cloned and pinned at `4e998724651b227def64f5be0cd60c0aa1552c35` in `third_party/SAFE`.
  `checkpoint/checkpoint-best.pth` is a real 5.8 MB binary (not an LFS pointer).
- Dataset revisions pinned: CNNDetection `f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2`, DiTFake `66105473704c6ebcc03cb971322bb95f04c7bdc4`.
- `progan_train.7z.*` structure verified with `7z l -slt` on sparse placeholders (`scripts/verify_7z_structure.py`):
  single member `progan_train.zip`, Method **Copy**, 74,924,002,746 bytes, CRC 155BF391, at offset 32.
  Output: `data/meta/progan_train_7z_listing.txt`.
- Bandwidth measured ~2.9 MB/s (single stream, concurrent with pip).

## Storage plan
Full volumes (69.8 GiB) + extracted inner zip (69.8 GiB) + 30 GiB reserve > 156 GiB free → not allowed.
Decision: random-access the stored inner ZIP over HTTP ranges (`src/safe_oel/remote.py`), fetch only selected
members, verify each against central-directory CRC-32 and size, SHA-256 the retained bytes. Peak ≈ 1.7 GB val/test
zips + ~2–4 GB retained images + ~6 GB venv.

- 22:13 `make doctor` passed (reports/doctor.json): torch 2.8.0+cu126, cuDNN 9.10, SAFE params 1,438,274, DWT fwd/bwd finite,
  env lock env/requirements.lock (92 pkgs), free 146 GiB, planned peak 8.5 GiB.
- val/test zips downloaded and SHA-256 verified against HF LFS oids (data/raw/*.verified).
- Train inner-zip central directory listed over HTTP ranges: 720,179 entries (data/meta/progan_train_members.csv).
- `make test`: 28 fixture tests pass (metrics reference case, audit failure cases, paired masking, JPEG, resume, app smoke).
- Shared init runs/init_seed42.pt, checksum 1395c27fc0efea00bdf17119a22ded2bd1b1bef9b3d850c213ba942a2b9db663.
- Protocol frozen on disk before training: docs/protocol.md. Provenance: docs/upstream.md.

- 23:2x `make data` complete (EXIT=0), rebuilt once after manual near-duplicate inspection:
  train 20,000 (2,500 per label × car/cat/chair/horse), val 1,600 (all 4-class official val), test 3,800
  (ProGAN 400 = 100 per label per class; FLUX/PixArt/SD3 500+500 each). Hard assertions pass, zero byte/pixel
  overlap, 0 pHash pairs ≤4 bits after excluding 2 train near-duplicates (manifests/manual_exclusions.csv).
  Exclusions: 203 DiTFake prompt-index reuse skips, 2 manual. No corrupt files.
  Manifest SHA-256: train 9f2f1e02…, val d0e2cd6c…, test 43f6ed87… (manifests/hashes.sha256).
  Shortcut flags: DiTFake real = COCO JPEG ~640×427, generated = 1024² PNG (format + resolution differ by label).

- 23:30 `make pilot` PROCEED (reports/pilot.md): official ckpt sanity ok (64 val imgs, real 0.043 vs gen 0.955 mean score,
  wrapper vs direct 1.2e-5); debug overfit 0.764→0.199; paired checks ok (192 samples, A masked 105); resume bitwise-equal;
  FP32 162 img/s, 0.79 s/update, peak alloc 2.8 GiB / reserved 6.3 GiB, GPU util 96%; estimate 1.46 h for both runs.
- 23:33 training queue launched. Training-path file hashes snapshotted: runs/training_path_sha256_at_A_start.txt
  (do NOT edit train/dataset/transforms/upstream/metrics/paths/configs until B finishes).
- Epochs 0-2 of A: loss ≈ ln2, val AP ≈ 0.49-0.57, near-constant scores. Investigated: labels balanced/correct, inputs
  render correctly (crops, rotation, jitter, masks), HH band small but normalised by BN; i.e. an optimisation plateau
  under the unchanged upstream recipe (3,140 updates vs ~22,500 upstream at 4-class scale). No settings changed.

- 00:18 A_full DONE: 20 epochs, 3,140 steps, 2,676 s, best epoch index 18 (19 of 20), val AP 0.99967.
- 01:02 B_no_mask DONE: 20 epochs, 3,140 steps, 2,669 s, best epoch index 17 (18 of 20), val AP 0.99986. QUEUE_EXIT=0.
  B left the plateau around epoch 7, A around epoch 10. Peak VRAM per run: 2.76 GiB allocated, 4.18 GiB reserved.
- 01:03 `make freeze`: config diff shows 39 of 43 fields identical; only run_id, variant and two hashes differ, and the
  training-path files were unchanged. runs/frozen.json is read-only: A threshold 0.492836 (val bacc 0.9938), B 0.557195
  (0.9956). best_weights.pt is chmod read-only. Checkpoint SHA-256: A a7cfc99e…, B 99526534….
- 01:04 `make evaluate` (once): 30,400 rows = 3,800 × 4 × 2, verify ok (runs/eval/verify.json), condition audit written.
- `make latency`: batch-1 median 2.70 ms (A) and 2.71 ms (B), p95 2.75/2.81 ms.
- `make report`: tables, 2,000-draw paired bootstrap, and figures. Primary Δ AP (full − no_mask, original) for the unseen
  mean is −0.47 pp [−0.69, −0.27]. At Q95, unseen AP drops 40–50 pp.
- CLI vs locked table parity: 8/8 scores exactly equal (test_84d588fa2e8173a5). The notebook parity cell gives max diff 0.0.
  The report reader now uses round-trip float parsing (pandas' default parser differed at 1e-17); bootstrap unchanged.
- Demo verified on 127.0.0.1:8501 (HTTP 200, bound to loopback only). Screenshots in reports/screenshot_demo*.png
  (failure fake_2075 and stable fake_1256, DiTFake FLUX, Apache-2.0). A truncated upload is rejected gracefully and no
  upload is logged or saved.
- Notebook executed without errors: reports/private/walkthrough_executed.ipynb (source notebooks/walkthrough.ipynb).
- Docs written: README.md, reports/report.md, MODEL_CARD.md, docs/viva_guide.md, docs/slides_and_cv.md,
  docs/reproduce_checklist.md. `make doctor` reran and the env lock was refreshed (121 packages). `make test`: 29 passed.
  public_safe/ assembled (98 files, no dataset images or checkpoints; NOT published).

## Running processes
None (training, evaluation and demo sessions have ended).

## Blockers
None.

## Next command
Demo: `make demo`, then open http://127.0.0.1:8501. Regenerate the report without a GPU: `make report`.
Do NOT rerun training or evaluation: the test is locked.
