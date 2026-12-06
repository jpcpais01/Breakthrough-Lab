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

arm() {
  say "arm $1"
  python -m galileo.train --arm "$1" --minutes "${MINUTES:-30}" --out "galileo/runs/${1/:/_}" \
    > /dev/null 2>> "$LOG" || say "arm $1 FAILED"
}

arm full
# Stage B: the full model teaches itself the held-out laws, graded only by the checker.
if [ -f galileo/runs/full/model.pt ] && [ ! -f galileo/runs/stageB_full/model.pt ]; then
  say "stage B on the held-out laws"
  python -m galileo.selftrain --ckpt galileo/runs/full/model.pt --replay full --out galileo/runs/stageB_full \
    --laws mechanics.damped_oscillator waves.klein_gordon relativity.relativistic_force quantum.ground_state \
    --rounds 8 --pose 400 --beam 8 --samples 16 --minutes 1.5 --batch 256 --lr 1e-4 --n-test 300 \
    --feed-workers 8 > /dev/null 2>> "$LOG" || say "stage B FAILED"
fi
# Its control: the same rounds and minutes of ordinary training, no self-taught answers.
if [ -f galileo/runs/full/model.pt ] && [ ! -f galileo/runs/stageB_control/model.pt ]; then
  say "stage B control"
  python -m galileo.selftrain --ckpt galileo/runs/full/model.pt --replay full --out galileo/runs/stageB_control \
    --laws mechanics.damped_oscillator waves.klein_gordon relativity.relativistic_force quantum.ground_state \
    --rounds 8 --pose 400 --beam 8 --samples 16 --minutes 1.5 --batch 256 --lr 1e-4 --n-test 300 \
    --feed-workers 8 --share 0 > /dev/null 2>> "$LOG" || say "stage B control FAILED"
fi
# Test 4: can the full model crack the long held-out laws from 50 fresh pairs where brute force cannot?
if [ -f galileo/runs/full/model.pt ] && [ ! -f galileo/runs/reuse_long.json ]; then
  say "test 4: long law families, model against brute force"
  python -m galileo.reuse --ckpt galileo/runs/full/model.pt --out galileo/runs/reuse_long.json \
    --names link.rel_momentum link.rel_kinetic link.rel_force link.damped_force link.oscillator_energy \
    --pairs 50 --budget 10 --n-test 200 > galileo/runs/reuse_long.log 2>> "$LOG" || say "test 4 FAILED"
fi
# full-norandom is the ablation of Amendment 1 (the full arm as first registered), no line.
for ARM in ceiling single:mechanics single:waves single:relativity single:quantum random full-norandom; do
  arm "$ARM"
done
# The bridge finder as a tool, on textbook pairs: the full model never saw these laws, ceiling did.
for M in full ceiling; do
  [ -f galileo/runs/$M/model.pt ] && python -m galileo.bridge --demo --ckpt galileo/runs/$M/model.pt \
    > galileo/runs/BRIDGES_$M.txt 2>> "$LOG"
done
python -m galileo.report --md galileo/runs/RESULTS.md > /dev/null 2>> "$LOG"
say "ALL DONE"
