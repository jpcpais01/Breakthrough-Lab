#!/bin/bash
# Run job files dropped into runs/q/ one after another, in name order.
cd "$(dirname "$0")"
while true; do
  next=$(ls runs/q/*.json 2>/dev/null | head -1)
  if [ -n "$next" ]; then
    name=$(basename "$next" .json)
    mv "$next" "runs/$name.json"
    python3 core.py "runs/$name.json" "runs/$name.jsonl" 4 2> "runs/$name.log"
  else
    sleep 5
  fi
done
