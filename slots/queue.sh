#!/bin/sh
# usage: sh queue.sh jobfile ; each line: <name> <args...>
while read name rest; do
  [ -f runs/$name.json ] && continue
  echo "START $name $(date -u +%H:%M:%S)"
  python3 train.py $rest --out runs/$name.json > runs/$name.log 2>&1
  echo "DONE $name $(date -u +%H:%M:%S) $(tail -1 runs/$name.log | cut -c1-200)"
done < $1
echo "QUEUE DONE"
