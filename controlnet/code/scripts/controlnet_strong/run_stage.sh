#!/usr/bin/env bash
# Usage (inside tmux):  scripts/controlnet_strong/run_stage.sh STAGE UNTIL_IMAGES [extra train_strong.py args]
# Resumes automatically from outputs/controlnet-strong/training/resume.pt if present.
set -uo pipefail
cd /root/creative_gen && source scripts/controlnet_strong/env.sh
[[ -n "${TMUX:-}" ]] || { echo "Run inside a detached tmux session."; exit 2; }
stage=$1; until=$2; shift 2
case "$stage" in
  1) data=(--manifest $RUN/data/train-512.jsonl --latents $RUN/data/latents-512) ;;
  2) data=(--manifest $RUN/data/train-1024.jsonl --latents $RUN/data/latents-1024) ;;
  *) echo "unknown stage $stage"; exit 2 ;;
esac
log=$RUN/logs/${LOG_TAG:-stage$stage}.log
{
  echo "=== $(date -u +%FT%TZ) tmux=$(tmux display-message -p '#S') stage=$stage until_images=$until args=$*"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  df -h / | tail -1; free -g | sed -n 2p
} >> "$log"
export TRANSFORMERS_VERBOSITY=error
$PY -u scripts/controlnet_strong/train_strong.py --stage "$stage" "${data[@]}" --until-images "$until" "$@" >> "$log" 2>&1; rc=$?
echo "=== exit $(date -u +%FT%TZ) status=$rc" >> "$log"
