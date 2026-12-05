"""Write-up Fig. 2 / poster: the code-drawn house line drawing through SDXL + the team ControlNet (anime prompt, seed 190).

Uses the ControlNet release's own generator (controlnet/code/kaist_style_generator.py: guide loading, sampler settings,
generation) unchanged. Only the pipeline is loaded here, because that script expects SDXL in controlnet/code/models/ and a
newer diffusers (`dtype=`); this loader works with requirements.txt (diffusers 0.31) and with SDXL from Hugging Face or
LIVINGLIGHT_SDXL (a local diffusers folder).

    python tools/window/fig2_house.py            # -> outputs/fig2/house-sketch-anime-seed190.png

The committed image is controlnet/examples/house-sketch-anime-seed190.png. Regenerated here with diffusers 0.33 it differs
only slightly (mean 0.8 of 255 per pixel; library version), not in content.
"""
import importlib.util
import os
import sys
from pathlib import Path

import torch
from diffusers import ControlNetModel, DPMSolverMultistepScheduler, StableDiffusionXLControlNetPipeline

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("kaist_style_generator", ROOT / "controlnet/code/kaist_style_generator.py")
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)

SDXL = os.environ.get("LIVINGLIGHT_SDXL", "stabilityai/stable-diffusion-xl-base-1.0")
CN = Path(os.environ.get("LIVINGLIGHT_CN_DIR", ROOT / "controlnet"))
GUIDE = ROOT / "controlnet/examples/house-sketch-input.png"
PROMPT = "anime style illustration of a small house with a pitched roof and a chimney, clean cel shading, vibrant colors"


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/fig2/house-sketch-anime-seed190.png"
    d = G.DEFAULTS
    guide = G.load_guide(GUIDE, 1024, d["low"], d["high"], sketch=True)            # as: --sketch --size 1024
    cn = ControlNetModel.from_pretrained(CN, variant="fp16", torch_dtype=torch.float16)
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(SDXL, controlnet=cn, variant="fp16", torch_dtype=torch.float16,
                                                               add_watermarker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++",
                                                             solver_order=2, use_karras_sigmas=True)
    pipe.vae.enable_slicing(); pipe.to("cuda")
    image = G.generate(pipe, guide, PROMPT, 190, d["steps"], d["cfg"], d["strength"], d["control_end"])
    G.save_image(image, out, {"guide": str(GUIDE.relative_to(ROOT)), "prompt": PROMPT, "seed": 190, **d})
    print(out)


if __name__ == "__main__":
    main()
