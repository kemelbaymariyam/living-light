#!/usr/bin/env bash
# Micro-batch memory/throughput benchmark at 512 px (effective batch ~16), no probes, no resume writes.
cd /root/creative_gen && source scripts/controlnet_strong/env.sh
for cfg in "$@"; do
  mb=${cfg%x*}; acc=${cfg#*x}
  echo "=== micro-batch $mb x accumulation $acc ==="
  $PY -u scripts/controlnet_strong/train_strong.py --manifest $RUN/data/train-512.jsonl \
    --latents $RUN/data/latents-512 --training-dir $RUN/training-bench --no-probes --no-save \
    --limit 600 --micro-batch $mb --accumulation $acc --until-images 100000000 --max-updates ${BENCH_UPDATES:-6} --log-every 1 \
    ${BENCH_EXTRA:-} 2>&1 | grep -v torchvision | grep -E "step|timing|Error|error|memory|Traceback|attention|trainable|resume"
done
