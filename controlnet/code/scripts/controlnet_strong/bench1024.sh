#!/usr/bin/env bash
# Stage-2 (1024x768 / 768x1024) micro-batch memory test; no probes, no resume writes.
cd /root/creative_gen && source scripts/controlnet_strong/env.sh && export TRANSFORMERS_VERBOSITY=error
for cfg in "$@"; do
  mb=${cfg%x*}; acc=${cfg#*x}
  echo "=== micro-batch $mb x accumulation $acc ==="
  $PY -u scripts/controlnet_strong/train_strong.py --stage 2 --manifest $RUN/data/train-1024.jsonl \
    --latents $RUN/data/latents-1024 --training-dir $RUN/training-bench --no-probes --no-save --limit 1200 \
    --micro-batch $mb --accumulation $acc --until-images 100000000 --max-updates 6 --log-every 1 2>&1 \
    | grep -E '"step"|Error|Traceback'
done
