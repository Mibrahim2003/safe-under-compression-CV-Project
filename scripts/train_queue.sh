#!/usr/bin/env bash
# Sequential training queue: A (full) then B (no_mask). Resumable; exits nonzero on failure.
# Launch persistently:  tmux new -d -s safe_train 'bash scripts/train_queue.sh'
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p logs
for v in full no_mask; do
  echo "[$(date '+%F %T')] start $v" | tee -a logs/train_queue.log
  .venv/bin/python -m safe_oel.cli train "$v" 2>&1 | tee -a "logs/train_$v.log"
  echo "[$(date '+%F %T')] done $v" | tee -a logs/train_queue.log
done
echo "[$(date '+%F %T')] queue complete" | tee -a logs/train_queue.log
