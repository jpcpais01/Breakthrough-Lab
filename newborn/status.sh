#!/usr/bin/env bash
# A short status that fits in one paste.
cd "$(dirname "$0")/.."
RUN=newborn/runs/first_look
echo "== $(date -u +%H:%M) UTC | $(pgrep -f newborn/race.py > /dev/null && echo RUNNING || echo NOT RUNNING) | GPU $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2> /dev/null)"
grep -E "GPU:|data: done|measured|VERDICT|FAILED|Error|Traceback|Kill line|DONE" "$RUN/log.txt" 2> /dev/null | tail -9 | cut -c1-260
echo "-- latest"
tail -3 "$RUN/log.txt" 2> /dev/null | cut -c1-260
if [ -f "$RUN/RESULTS.md" ]; then echo "-- table so far"; sed -n '5,14p' "$RUN/RESULTS.md"; fi
