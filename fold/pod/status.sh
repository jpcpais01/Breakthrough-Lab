#!/usr/bin/env bash
# A short status that fits in one paste.
cd "$(dirname "$0")/.."
RUN=runs/race
echo "== $(date -u +%H:%M) UTC | $(pgrep -f pod/race.py > /dev/null && echo RUNNING || echo NOT RUNNING) | card $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2> /dev/null | head -1) | memory $(free -g | awk 'NR==2{print $3"/"$2" GB"}')"
grep -vE "^\s*$" "$RUN/log.txt" 2> /dev/null | tail -12 | cut -c1-220
grep -hE "Error|Traceback|Killed|FAILED|CUDA|assert" "$RUN"/*.txt 2> /dev/null | tail -4 | cut -c1-220
if [ -f "$RUN/RESULTS.md" ]; then echo "-- table so far"; grep -vE "^\s*$" "$RUN/RESULTS.md" | cut -c1-330; fi
