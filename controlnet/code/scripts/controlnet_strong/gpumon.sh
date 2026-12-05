#!/usr/bin/env bash
# Append GPU utilization/memory every 2 minutes (run in tmux session cn-strong-gpumon).
out=/root/creative_gen/outputs/controlnet-strong/logs/gpu.csv
[[ -s $out ]] || echo "utc,utilization.gpu [%],memory.used [MiB]" > "$out"
while true; do
  echo "$(date -u +%FT%TZ),$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1)" >> "$out"
  sleep 120
done
