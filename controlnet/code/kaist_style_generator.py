"""Generate an SDXL image with a team-authored guide and the locally trained Canny adapter."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionXLControlNetPipeline,
    StableDiffusionXLPipeline,
)
from PIL import Image, ImageOps, PngImagePlugin

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/stable-diffusion-xl-base-1.0"
RUN = ROOT / "outputs/controlnet-strong"  # team-trained line/sketch ControlNet (see outputs/controlnet-strong/README.md)
CONTROLNET = RUN / "checkpoint"
# strength 1.0 = the conditioning scale used for every probe of this checkpoint.
DEFAULTS = {"steps": 20, "cfg": 5.4, "strength": 1.0, "control_end": 0.91, "low": 100, "high": 200}


def edge_map(image, low=100, high=200):
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, low, high)


def sketch_lines(gray, threshold=128, min_area=6):
    """Dark-on-white drawing -> white-on-black lines: invert, threshold, drop specks (as training's sketch maps)."""
    lines = np.where(255 - np.asarray(gray) >= threshold, 255, 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((lines > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return (keep[labels] * 255).astype(np.uint8)


def load_guide(path, size, low, high, edge_input=False, sketch=False, threshold=128):
    with Image.open(path) as source:
        source = ImageOps.exif_transpose(source)
        if "A" in source.getbands() or "transparency" in source.info:
            matte = Image.new("RGBA", source.size, "black" if edge_input and not sketch else "white")
            source = Image.alpha_composite(matte, source.convert("RGBA"))
        image = source.convert("RGB")
    factor = size / max(image.size)
    dims = tuple(max(64, round(n * factor / 64) * 64) for n in image.size)
    if sketch:
        edges = sketch_lines(image.resize(dims, Image.Resampling.LANCZOS).convert("L"), threshold)
    elif edge_input:
        gray = np.asarray(image.resize(dims, Image.Resampling.BILINEAR).convert("L"))
        edges = np.minimum(gray.astype(np.int32) * 4, 255).astype(np.uint8)
    else:
        edges = edge_map(image.resize(dims, Image.Resampling.LANCZOS), low, high)
    if not edges.any():
        raise ValueError(f"The guide contains no visible edges: {path}")
    return Image.fromarray(edges).convert("RGB")


def load_pipeline(checkpoint=None, offload=False):
    if not torch.cuda.is_available():
        raise RuntimeError("SDXL generation requires a visible CUDA GPU.")
    options = {"variant": "fp16", "dtype": torch.float16, "use_safetensors": True, "local_files_only": True}
    if checkpoint is None:
        pipe = StableDiffusionXLPipeline.from_pretrained(MODEL, add_watermarker=False, **options)
    else:
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Trained ControlNet checkpoint missing: {checkpoint}")
        control = ControlNetModel.from_pretrained(checkpoint, **options)
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            MODEL, controlnet=control, add_watermarker=False, **options,
        )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2, use_karras_sigmas=True,
    )
    pipe.vae.enable_slicing()
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe


def generate(pipe, guide, prompt, seed, steps, cfg, strength, control_end, negative=""):
    width, height = guide.size
    options = {}
    if isinstance(pipe, StableDiffusionXLControlNetPipeline):
        options.update(image=guide, controlnet_conditioning_scale=strength, control_guidance_end=control_end)
    return pipe(
        prompt=prompt, width=width, height=height, num_inference_steps=steps, guidance_scale=cfg,
        negative_prompt=negative or None,
        generator=torch.Generator(device="cuda").manual_seed(seed), **options,
    ).images[0]


def save_image(image, output, metadata):
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = PngImagePlugin.PngInfo()
    fields.add_text("generation", json.dumps(metadata, ensure_ascii=False))
    draft = output.with_suffix(".partial")
    image.save(draft, format="PNG", pnginfo=fields)
    draft.replace(output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--guide", type=Path, required=True, help="A team-authored sketch or white-on-black line map.")
    cli.add_argument("--edge-input", action="store_true", help="Use a white-on-black line map directly.")
    cli.add_argument("--sketch", action="store_true",
                     help="Dark-on-white hand drawing: grayscale, invert, threshold to white-on-black lines.")
    cli.add_argument("--sketch-threshold", type=int, default=128, help="Ink threshold on the inverted gray image.")
    cli.add_argument("--prompt", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, default=CONTROLNET)
    cli.add_argument("--size", type=int, default=1024)
    cli.add_argument("--seed", type=int, default=190)
    cli.add_argument("--negative", default="")
    for key, value in DEFAULTS.items():
        cli.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    cli.add_argument("--offload", action="store_true")
    args = cli.parse_args()
    if args.size < 64 or args.size % 64:
        cli.error("--size must be a positive multiple of 64.")
    if not 0 <= args.low < args.high <= 255:
        cli.error("Canny thresholds must satisfy 0 <= low < high <= 255.")
    if args.steps < 1 or args.cfg < 1 or args.strength < 0 or not 0 < args.control_end <= 1:
        cli.error("Invalid sampling settings.")
    if args.sketch and args.edge_input:
        cli.error("--sketch and --edge-input are mutually exclusive.")
    guide = load_guide(args.guide, args.size, args.low, args.high, args.edge_input, args.sketch, args.sketch_threshold)
    pipe = load_pipeline(args.checkpoint, args.offload)
    image = generate(
        pipe, guide, args.prompt, args.seed, args.steps, args.cfg, args.strength, args.control_end, args.negative,
    )
    save_image(image, args.output, {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    print(args.output)


if __name__ == "__main__":
    main()
