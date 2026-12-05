"""Fixed generation probes: guide construction, SDXL(+ControlNet) sampling, edge-F1 control score, contact sheets."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import (
    DPMSolverMultistepScheduler, StableDiffusionXLControlNetPipeline, StableDiffusionXLPipeline,
)
from PIL import Image, ImageDraw, ImageOps

from conditions import thin, xdog

ROOT = Path(__file__).resolve().parents[2]
FRESH = ROOT / "outputs/controlnet-canny-fresh/data"
SETTINGS = {"steps": 20, "scheduler": "DPM++ 2M Karras", "cfg": 5.4, "conditioning_scale": 1.0,
            "control_guidance_start": 0.0, "control_guidance_end": 0.91, "negative": "zeros (force_zeros_for_empty_prompt)",
            "f1_tolerance_px_per_1024": 3, "output_canny": [100, 200], "xdog_probe": {"sigma": 1.6, "k": 1.6, "eps": 0.0, "phi": 100.0}}
STYLES = {
    "watercolor": "a watercolor painting of {}, soft washes of color on textured paper",
    "anime": "anime style illustration of {}, clean cel shading, vibrant colors",
    "photo": "a professional photograph of {}, natural light, sharp focus",
}
STYLE_ORDER = ("watercolor", "anime", "photo")
# 8 people-free held-out photos (validation-native, distinct creators); scenes paraphrase their human captions.
HELDOUT_SCENES = {
    "270f25208f428a20": "boats on a lake with houses, trees and hills behind",
    "439fcfdab8ec81a6": "white and brown buildings with green trees in front",
    "60354d45994ccf4c": "a building behind a wall with plants beside a path",
    "96dc04e48c612ce5": "houses and buildings along a road with cars and electric poles",
    "9f1c0207eb9f019e": "a river with trees, poles and a bridge",
    "cb5dd1e549840b89": "trees in front of buildings with arches",
    "f3831823c2dfbec2": "a building against the sky",
    "705e481c2cac611f": "a snowy street with lamp poles, signboards, buildings and trees",
}
DRAWINGS = {
    "building-window-grid": "a tall apartment building with a grid of windows",
    "two-buildings-horizon": "two buildings on the shore with the sea horizon behind them",
    "tree-pond": "a large tree beside a pond in a quiet park",
    "perspective-street": "a city street in perspective with buildings on both sides",
    "bridge": "an arched stone bridge over a river",
    "house": "a small house with a pitched roof and a chimney",
}


def _line(draw, points, width=3):
    draw.line(points, fill=255, width=width, joint="curve")


def drawing(name, size=(768, 1024)):
    w, h = size
    image = Image.new("L", size, 0)
    d = ImageDraw.Draw(image)
    if name == "building-window-grid":
        _line(d, [(0, 900), (w, 900)])
        d.rectangle((184, 210, 584, 900), outline=255, width=3)
        _line(d, [(164, 210), (604, 210)])
        _line(d, [(164, 190), (604, 190)])
        for row in range(8):
            for col in range(5):
                x, y = 214 + col * 76, 250 + row * 72
                d.rectangle((x, y, x + 44, y + 44), outline=255, width=3)
        d.rectangle((354, 830, 414, 900), outline=255, width=3)
    elif name == "two-buildings-horizon":
        _line(d, [(0, 700), (w, 700)])
        d.rectangle((70, 240, 330, 700), outline=255, width=3)
        _line(d, [(420, 420), (555, 300), (690, 420)])
        d.rectangle((420, 420, 690, 700), outline=255, width=3)
        for row in range(6):
            for col in range(3):
                x, y = 100 + col * 76, 280 + row * 66
                d.rectangle((x, y, x + 40, y + 36), outline=255, width=3)
        for col in range(3):
            x = 450 + col * 80
            d.rectangle((x, 470, x + 46, 530), outline=255, width=3)
        for k in range(4):
            _line(d, [(40 + 160 * k, 800 + 40 * (k % 2)), (130 + 160 * k, 800 + 40 * (k % 2))], 2)
    elif name == "tree-pond":
        _line(d, [(0, 560), (160, 520), (320, 545), (500, 500), (w, 540)])
        _line(d, [(200, 780), (214, 520)])
        _line(d, [(250, 780), (240, 520)])
        for cx, cy, r in ((227, 420, 120), (150, 470, 80), (310, 470, 85), (227, 300, 90)):
            d.arc((cx - r, cy - r, cx + r, cy + r), 150, 390, fill=255, width=3)
        d.ellipse((330, 800, 720, 940), outline=255, width=3)
        _line(d, [(0, 780), (w, 780)])
    elif name == "perspective-street":
        vp = (384, 440)
        _line(d, [(0, h), vp])
        _line(d, [(w, h), vp])
        _line(d, [(0, 120), vp])
        _line(d, [(w, 160), vp])
        _line(d, [(0, 850), vp])
        _line(d, [(w, 850), vp])
        for x in (60, 150, 230, 290):
            y0 = 120 + (440 - 120) * x / 384
            y1 = 850 - (850 - 440) * x / 384
            _line(d, [(x, y0), (x, y1)])
        for x in (708, 618, 538, 478):
            t = (w - x) / (w - 384)
            _line(d, [(x, 160 + (440 - 160) * t), (x, 850 - (850 - 440) * t)])
        _line(d, [(384, 1000), (384, 960)])
        _line(d, [(384, 900), (384, 870)])
    elif name == "bridge":
        _line(d, [(0, 380), (w, 380)])
        _line(d, [(0, 520), (w, 520)])
        _line(d, [(0, 490), (w, 490)])
        for cx in (128, 384, 640):
            d.arc((cx - 110, 560, cx + 110, 780), 180, 360, fill=255, width=3)
            _line(d, [(cx - 110, 670), (cx - 110, 760)])
            _line(d, [(cx + 110, 670), (cx + 110, 760)])
        _line(d, [(0, 760), (w, 760)])
        _line(d, [(0, 525), (0, 760)])
        for x in range(0, w, 48):
            _line(d, [(x, 490), (x, 520)], 2)
        for k in range(5):
            _line(d, [(60 + 150 * k, 860 + 30 * (k % 2)), (150 + 150 * k, 860 + 30 * (k % 2))], 2)
    elif name == "house":
        _line(d, [(0, 820), (w, 820)])
        d.rectangle((174, 500, 594, 820), outline=255, width=3)
        _line(d, [(134, 520), (384, 290), (634, 520)])
        d.rectangle((474, 330, 524, 420), outline=255, width=3)
        d.rectangle((344, 660, 424, 820), outline=255, width=3)
        for x in (214, 484):
            d.rectangle((x, 580, x + 80, 660), outline=255, width=3)
            _line(d, [(x + 40, 580), (x + 40, 660)], 2)
            _line(d, [(x, 620), (x + 80, 620)], 2)
        _line(d, [(364, 820), (300, h)])
        _line(d, [(404, 820), (470, h)])
    else:
        raise KeyError(name)
    return np.asarray(image)


def fit_crop(image, size):
    return ImageOps.fit(image, size, Image.Resampling.LANCZOS)


def build_guides(directory):
    """Create the fixed probe guide PNGs and return the probe list (deterministic)."""
    directory.mkdir(parents=True, exist_ok=True)
    probes = []
    rows = {json.loads(line)["id"]: json.loads(line) for line in (FRESH / "validation-native.jsonl").open()}
    picks = [rows[image_id] for image_id in HELDOUT_SCENES]
    for row in picks:
        with Image.open(FRESH / row["image"]) as source:
            photo = ImageOps.exif_transpose(source).convert("RGB")
        size = (1024, 768) if photo.width >= photo.height else (768, 1024)
        gray = cv2.cvtColor(np.asarray(fit_crop(photo, size)), cv2.COLOR_RGB2GRAY)
        scene = HELDOUT_SCENES[row["id"]]
        x = SETTINGS["xdog_probe"]
        for kind, guide in (("canny", cv2.Canny(gray, 100, 200)),
                            ("xdog", xdog(gray, sigma=x["sigma"], k=x["k"], eps=x["eps"], phi=x["phi"])[0])):
            probes.append({"name": f"heldout-{row['id']}-{kind}", "group": "heldout", "source": row["id"],
                           "scene": scene, "guide": guide})
    for name, scene in DRAWINGS.items():
        probes.append({"name": f"drawing-{name}", "group": "drawing", "source": name, "scene": scene,
                       "guide": drawing(name)})
    for path in sorted((directory.parent / "team-sketches").glob("*")):
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        from conditions import sketch_from_drawing
        with Image.open(path) as source:
            gray = np.asarray(ImageOps.exif_transpose(source).convert("L"))
        size = (1024, 768) if gray.shape[1] >= gray.shape[0] else (768, 1024)
        gray = np.asarray(fit_crop(Image.fromarray(gray), size))
        probes.append({"name": f"team-{path.stem}", "group": "team", "source": path.name,
                       "scene": path.stem.replace("-", " ").replace("_", " "), "guide": sketch_from_drawing(gray)})
    with Image.open(ROOT / "kaist.jpg") as source:
        kaist = fit_crop(ImageOps.exif_transpose(source).convert("RGB"), (768, 1024))
    probes.append({"name": "kaist-canny", "group": "kaist", "source": "kaist.jpg",
                   "scene": "a modern university campus building with trees in front",
                   "guide": cv2.Canny(cv2.cvtColor(np.asarray(kaist), cv2.COLOR_RGB2GRAY), 100, 200)})
    for index, probe in enumerate(probes):
        style = STYLE_ORDER[index % len(STYLE_ORDER)]
        probe.update({"index": index, "style": style, "prompt": STYLES[style].format(probe["scene"]),
                      "seed": 5000 + index, "size": [probe["guide"].shape[1], probe["guide"].shape[0]]})
        path = directory / f"{probe['name']}.png"
        Image.fromarray(probe["guide"]).save(path)
        probe["guide_path"] = str(path.relative_to(ROOT))
        probe["guide_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Fixed "different guide": next probe of the same size and kind (photo edges vs drawn lines), other source.
    kind = {"heldout": "photo", "kaist": "photo", "drawing": "drawn", "team": "drawn"}
    for probe in probes:
        same = [p for p in probes if p["size"] == probe["size"] and p["source"] != probe["source"]
                and kind[p["group"]] == kind[probe["group"]]]
        if not same:
            same = [p for p in probes if p["size"] == probe["size"] and p["source"] != probe["source"]]
        later = [p for p in same if p["index"] > probe["index"]]
        probe["other"] = (later or same)[0]["name"]
    return probes


def load_guides(lock):
    probes = []
    for entry in lock["probes"]:
        path = ROOT / entry["guide_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["guide_sha256"]:
            raise RuntimeError(f"Probe guide changed after lock: {path}")
        probes.append({**entry, "guide": np.asarray(Image.open(path).convert("L"))})
    return probes


def scheduler_for(config):
    return DPMSolverMultistepScheduler.from_config(
        config, algorithm_type="dpmsolver++", solver_order=2, use_karras_sigmas=True)


@torch.no_grad()
def generate(unet, vae, scheduler_config, embeds, probe, control=None, dtype=torch.bfloat16):
    """embeds: dict prompt -> (tokens[1,77,2048], pooled[1,1280]) on CPU."""
    tokens, pooled = embeds[probe["prompt"]]
    tokens, pooled = tokens.to("cuda", dtype), pooled.to("cuda", dtype)
    width, height = probe["size"]
    common = dict(prompt_embeds=tokens, pooled_prompt_embeds=pooled,
                  negative_prompt_embeds=torch.zeros_like(tokens), negative_pooled_prompt_embeds=torch.zeros_like(pooled),
                  width=width, height=height, num_inference_steps=SETTINGS["steps"], guidance_scale=SETTINGS["cfg"],
                  generator=torch.Generator(device="cuda").manual_seed(probe["seed"]), output_type="latent")
    parts = dict(vae=vae, text_encoder=None, text_encoder_2=None, tokenizer=None, tokenizer_2=None, unet=unet,
                 scheduler=scheduler_for(scheduler_config))
    if control is None:
        pipe = StableDiffusionXLPipeline(**parts, add_watermarker=False)
        extra = {}
    else:
        pipe = StableDiffusionXLControlNetPipeline(**parts, controlnet=control, add_watermarker=False)
        guide = Image.fromarray(probe["guide"]).convert("RGB")
        extra = dict(image=guide, controlnet_conditioning_scale=SETTINGS["conditioning_scale"],
                     control_guidance_start=SETTINGS["control_guidance_start"],
                     control_guidance_end=SETTINGS["control_guidance_end"])
    pipe.set_progress_bar_config(disable=True)
    with torch.autocast("cuda", dtype=dtype):
        latents = pipe(**common, **extra).images
    latents = latents.to(vae.device, dtype=vae.dtype) / vae.config.scaling_factor
    image = vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
    return Image.fromarray((image * 255).round().astype(np.uint8))


def edge_f1(output_rgb, guide):
    out = cv2.Canny(cv2.cvtColor(np.asarray(output_rgb), cv2.COLOR_RGB2GRAY), *SETTINGS["output_canny"]) > 0
    ref = thin(guide > 127)
    tolerance = SETTINGS["f1_tolerance_px_per_1024"] * max(guide.shape) / 1024
    if not out.any() or not ref.any():
        return 0.0
    dist_ref = cv2.distanceTransform((~ref).astype(np.uint8), cv2.DIST_L2, 3)
    dist_out = cv2.distanceTransform((~out).astype(np.uint8), cv2.DIST_L2, 3)
    precision = float((dist_ref[out] <= tolerance).mean())
    recall = float((dist_out[ref] <= tolerance).mean())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def score(images, probes):
    by_name = {p["name"]: p for p in probes}
    cases = {}
    for probe in probes:
        image = images[probe["name"]]
        matched = edge_f1(image, probe["guide"])
        other = edge_f1(image, by_name[probe["other"]]["guide"])
        cases[probe["name"]] = {"f1_matched": round(matched, 4), "f1_other": round(other, 4),
                                "control": round(matched - other, 4), "group": probe["group"]}
    groups = {}
    for group in sorted({c["group"] for c in cases.values()}):
        values = [c["control"] for c in cases.values() if c["group"] == group]
        groups[group] = round(float(np.mean(values)), 4)
    return {"control_score": round(float(np.mean([c["control"] for c in cases.values()])), 4),
            "control_by_group": groups, "cases": cases}


def contact_sheet(probes, baselines, outputs, path, title, tile=288):
    """Rows of [guide | plain SDXL | ControlNet], two probes per row."""
    from PIL import ImageFont
    font = ImageFont.load_default()
    cols = 2
    rows = (len(probes) + cols - 1) // cols
    cell_w, cell_h = tile, tile * 4 // 3
    sheet = Image.new("RGB", (cols * 3 * cell_w + (cols - 1) * 12, 28 + rows * (cell_h + 16)), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 6), title, fill=(255, 255, 255), font=font)
    for i, probe in enumerate(probes):
        x0 = (i % cols) * (3 * cell_w + 12)
        y0 = 28 + (i // cols) * (cell_h + 16)
        tiles = [Image.fromarray(probe["guide"]).convert("RGB"), baselines[probe["name"]], outputs[probe["name"]]]
        for j, img in enumerate(tiles):
            thumb = img.copy()
            thumb.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x0 + j * cell_w, y0 + 14))
        draw.text((x0 + 2, y0), f"{probe['name'][:42]} [{probe['style']}]", fill=(255, 220, 120), font=font)
    sheet.save(path)
