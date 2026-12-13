# SAFE under compression. Each target has an equivalent shell command shown in README.md.
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
PY := .venv/bin/python
export PYTHONPATH := src
export CUBLAS_WORKSPACE_CONFIG := :4096:8

.PHONY: doctor data test pilot train freeze evaluate report demo latency

doctor:
	$(PY) -m safe_oel.cli doctor

data:
	$(PY) -m safe_oel.cli data 2>&1 | tee -a logs/data.log

test:
	$(PY) -m pytest -q tests

pilot:
	$(PY) -m safe_oel.cli pilot 2>&1 | tee logs/pilot.log

# Sequential A then B; nonzero exit on failure. Run inside tmux: scripts/train_queue.sh
train:
	bash scripts/train_queue.sh

freeze:
	$(PY) -m safe_oel.cli freeze

evaluate:
	$(PY) -m safe_oel.cli evaluate 2>&1 | tee -a logs/evaluate.log

latency:
	$(PY) -m safe_oel.cli latency

report:
	$(PY) -m safe_oel.cli report

demo:
	.venv/bin/streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
