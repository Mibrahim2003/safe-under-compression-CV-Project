# Team checklist: reproduce one score and one table

Run everything from the project root. Each step should take minutes and none of them retrains a model.

## 0. Environment (once)
- [ ] `source .venv/bin/activate` (or rebuild the venv with `bash scripts/install.sh`)
- [ ] `make doctor`: expect `"safe_trainable_params": 1438274` and `"grads_finite": true`.
- [ ] `make test`: every test passes. These are offline FIXTURE tests and never touch the real results.

## 1. Reproduce one score (exact parity with the locked evaluation)
- [ ] Pick a test image ID, e.g. the first row of `manifests/test.csv`:
      `head -2 manifests/test.csv | tail -1 | cut -d, -f1,7`
- [ ] Score it with both frozen models under all four conditions:
      `PYTHONPATH=src .venv/bin/python -m safe_oel.cli score data/images/<relative_path>`
- [ ] Compare with the locked table: `grep <image_id> runs/eval/predictions.csv`.
      The `score` values must match exactly. CLI, evaluation and demo all call `src/safe_oel/inference.py` at batch
      size 1.
- [ ] Optional: upload the same file in the demo (`make demo`, then open http://127.0.0.1:8501) and check that the
      Original score shown matches.

## 2. Reproduce one table (no GPU needed)
- [ ] `make report`. This regenerates `reports/tables/*.csv` and `reports/figures/*.png` from
      `runs/eval/predictions.csv` and `runs/frozen.json` alone.
- [ ] Open `reports/tables/metrics_long.csv`. Filter `model=full, generator_group=FLUX.1-schnell, condition=original`
      and check `tn, fp, fn, tp` against `reports/figures/confusion_original.png`.
- [ ] By hand: accuracy = (tn+tp)/n, real FPR = fp/(fp+tn), generated FNR = fn/(fn+tp). The results must equal the CSV
      columns.
- [ ] Bootstrap: `reports/tables/bootstrap.csv`. Rerunning `make report` must give identical numbers, because the
      seed is fixed at 2025.

## 3. What not to do
- Don't edit `runs/frozen.json` (it's read-only), the manifests or the thresholds.
- Don't rerun `make evaluate` to "try again". It resumes and verifies, and rescoring after looking at results is not
  allowed by the protocol.
- Never present FIXTURE outputs (`data/fixtures`, `SAFE_DEMO_FIXTURE=1`) as results.
