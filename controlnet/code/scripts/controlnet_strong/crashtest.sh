#!/usr/bin/env bash
# Crash-recovery test: train with resume every 3 updates, SIGKILL mid-run, restart, compare per-update losses.
cd /root/creative_gen && source scripts/controlnet_strong/env.sh
dir=$RUN/training-crashtest; rm -rf $dir; mkdir -p $dir
args=(--manifest $RUN/data/train-512.jsonl --latents $RUN/data/latents-512 --training-dir $dir
      --no-probes --limit 600 --micro-batch 16 --accumulation 2 --until-images 100000000 --resume-every 3 --log-every 1)
$PY -u scripts/controlnet_strong/train_strong.py "${args[@]}" > $dir/run1.log 2>&1 &
pid=$!
until grep -q '"step": 8,' $dir/run1.log; do sleep 1; if ! kill -0 $pid 2>/dev/null; then echo "run1 died"; tail $dir/run1.log; exit 1; fi; done
kill -9 $pid; sleep 3; pkill -9 -f "training-crashtest" ; sleep 2
echo "killed run1 after step 8 (last resume.pt at step 6)"
$PY -u scripts/controlnet_strong/train_strong.py "${args[@]}" --max-updates 4 > $dir/run2.log 2>&1
grep -h '"step"' $dir/run1.log | cut -c1-80; echo ---; grep -h 'resume\|"step"' $dir/run2.log | cut -c1-120
