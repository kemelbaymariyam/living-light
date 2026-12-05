#!/usr/bin/env bash
# Longer 1024-px run from the deliverable (step-003459), fresh optimizer; waits for the latent cache, then trains.
cd /root/creative_gen && source scripts/controlnet_strong/env.sh && export TRANSFORMERS_VERBOSITY=error
R=$RUN/run-1024; log=$R/train.log; mkdir -p $R/training $R/checkpoints
until grep -q "^done" $RUN/logs/latents-1024-all.log 2>/dev/null; do sleep 20; done
{ echo "=== $(date -u +%FT%TZ) tmux=$(tmux display-message -p '#S') args=$*"; nvidia-smi --query-gpu=memory.used --format=csv,noheader; df -h / | tail -1; } >> $log
$PY -u scripts/controlnet_strong/train_strong.py --run $R --training-dir $R/training --stage 2 \
  --manifest $RUN/data/train-1024-all.jsonl --latents $RUN/data/latents-1024-all --init $RUN/checkpoints/step-003459 \
  --micro-batch 6 --accumulation 2 --probe-every 8000 --skip-start-probe --export-best-only \
  --nonatomic-resume-fallback "$@" >> $log 2>&1; rc=$?
echo "=== exit $(date -u +%FT%TZ) status=$rc" >> $log
