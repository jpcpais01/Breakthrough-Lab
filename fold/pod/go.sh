#!/usr/bin/env bash
# One command to set up and start the race on a pod (rules: fold/RACE.md).
# Safe to run again: every stage keeps its result and is skipped when it is there.
set -u
cd "$(dirname "$0")/.."
RUN=runs/race
mkdir -p "$RUN"
export HF_HOME="${HF_HOME:-$PWD/.hf}"
if [ "${1:-}" = "fresh" ]; then          # new code: forget the scores, keep the downloaded text
  shift
  pkill -f "pod/race.py"; pkill -f "fast.py run"; pkill -f "gpt.py train"; sleep 3
  rm -f "$RUN"/count_*.json "$RUN"/gpt_*.json "$RUN"/results.json "$RUN"/RESULTS.md "$RUN"/warm.done runs/fast_race*.json
  [ -f "$RUN/log.txt" ] && mv "$RUN/log.txt" "$RUN/log_before_$(date +%H%M%S).txt"
  echo "Cleared the earlier scores. The downloaded text is kept."
fi
if pgrep -f "pod/race.py" > /dev/null; then
  echo "The race is already running."
else
  python3 -c "import torch; x = torch.randn(64, 64, device='cuda'); print((x @ x).sum().item())" > /dev/null 2>&1 || {
    echo "PyTorch on this pod cannot use the graphics card. Installing a build that can (about 3 minutes)."
    python3 -m pip install -q --upgrade torch --index-url https://download.pytorch.org/whl/cu128
  }
  python3 -m pip install -q numpy numba scipy scikit-learn tokenizers pyarrow huggingface_hub 2>&1 | grep -v "WARNING: Running pip as" || true
  nohup python3 -u pod/race.py >> "$RUN/log.txt" 2>&1 &
  sleep 5
  echo "Started. It keeps running if you close this window. About 40 minutes."
fi
echo "Check on it any time with:   bash $PWD/pod/status.sh"
