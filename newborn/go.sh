#!/usr/bin/env bash
# One command to set up and start the first look on a GPU pod.
# Safe to run again: every stage resumes from what is already on disk.
set -u
cd "$(dirname "$0")/.."
RUN=newborn/runs/first_look
mkdir -p "$RUN"
export HF_HOME="${HF_HOME:-$PWD/.hf}"
if pgrep -f "newborn/race.py" > /dev/null; then
  echo "The race is already running."
else
  python3 -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" 2> /dev/null || {
    echo "PyTorch on this pod cannot use the GPU. Installing a build that can (about 3 minutes)."
    python3 -m pip install -q --upgrade torch --index-url https://download.pytorch.org/whl/cu128
  }
  python3 -m pip install -q datasets pyppmd matplotlib numpy 2>&1 | grep -v "WARNING: Running pip as" || true
  nohup python3 -u newborn/race.py "$@" >> "$RUN/log.txt" 2>&1 &
  sleep 5
  echo "Started. It keeps running if you close this window."
fi
echo "Check on it any time with:   bash $PWD/newborn/status.sh"
