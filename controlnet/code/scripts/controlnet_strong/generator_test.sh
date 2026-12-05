#!/usr/bin/env bash
# One 1024 px generation per mode through kaist_style_generator.py, printing peak allocated GPU memory.
cd /root/creative_gen && source scripts/controlnet_strong/env.sh && export TRANSFORMERS_VERBOSITY=error
out=$RUN/generator-test
run() {
  $PY - "$@" <<'PYEOF'
import runpy, sys, torch
sys.argv = ["kaist_style_generator.py"] + sys.argv[1:]
runpy.run_path("kaist_style_generator.py", run_name="__main__")
print(f"peak_allocated_gib={torch.cuda.max_memory_allocated() / 2**30:.2f} peak_reserved_gib={torch.cuda.max_memory_reserved() / 2**30:.2f}")
PYEOF
}
run --guide kaist.jpg --prompt "a watercolor painting of a modern university campus building with trees in front, soft washes of color on textured paper" --output $out/kaist-canny-watercolor-seed190.png --seed 190
run --guide $out/house-sketch-input.png --sketch --prompt "anime style illustration of a small house with a pitched roof and a chimney, clean cel shading, vibrant colors" --output $out/house-sketch-anime-seed190.png --seed 190
