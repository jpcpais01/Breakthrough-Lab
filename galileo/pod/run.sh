#!/usr/bin/env bash
# The whole pre-registered test on one GPU pod (PREREG.md). Safe to start
# again after a stop: finished arms are skipped. MINUTES=60 for the rerun
# the void rule asks for.
set -u
cd "$(dirname "$0")/../.."
mkdir -p galileo/runs
LOG=galileo/runs/queue.log
say() { echo "$(date -u '+%H:%M:%S') $*" >> "$LOG"; }

say "setup"
pip install -q sympy==1.14.0 >> "$LOG" 2>&1     # the version the test sets and brute force were made with
python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || pip install -q torch >> "$LOG" 2>&1
python -c "import torch; print('gpu', torch.cuda.get_device_name(0), 'torch', torch.__version__)" >> "$LOG" 2>&1 \
  || { say "NO GPU, stopping"; exit 1; }
python -c "from galileo.gen import cpus; print('cpus', cpus())" >> "$LOG" 2>&1

say "smoke test: tiny model, every code path on the GPU"
python -m galileo.train --arm full --minutes 0.3 --out galileo/runs/_smoke --width 64 --layers 1 \
  --heads 2 --looks 1 --n-law 4 --n-link 4 > galileo/runs/_smoke.log 2>&1 \
  || { say "SMOKE FAILED, see galileo/runs/_smoke.log"; exit 1; }

for ARM in full ceiling single:mechanics single:waves single:relativity single:quantum random; do
  say "arm $ARM"
  python -m galileo.train --arm "$ARM" --minutes "${MINUTES:-30}" --out "galileo/runs/${ARM/:/_}" \
    > /dev/null 2>> "$LOG" || say "arm $ARM FAILED"
done
python -m galileo.report --md galileo/runs/RESULTS.md > /dev/null 2>> "$LOG"
say "ALL DONE"
