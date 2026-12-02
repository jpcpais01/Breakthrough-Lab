#!/bin/sh
# The final exam, run once after the design was frozen (2026-12-02 09:51 UTC).
echo 1000 > /proc/$$/oom_score_adj
cd "$(dirname "$0")/.."
python fold.py --tag final_off --fold off --half both
python fold.py --tag final --fold data/rules_c3_r2.npy --trust 0.5 --half both
