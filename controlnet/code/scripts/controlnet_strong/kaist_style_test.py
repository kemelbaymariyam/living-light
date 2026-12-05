"""Style sweep on kaist.jpg with the trained ControlNet (Canny 100/200, strength 1.0, same seed) via kaist_style_generator."""
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import kaist_style_generator as K  # noqa: E402

STRENGTH = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
OUT = ROOT / "outputs/controlnet-strong/kaist-style-test" / f"strength-{STRENGTH:.2f}"
SCENE = ("a modern university campus at sunset, a large glass building on concrete pillars on the right, "
         "a cantilevered building in the distance, a pond with a stone railing, a pine tree and green bushes")
STYLES = {
    "watercolor": f"a watercolor painting of {SCENE}, soft washes of color on textured paper",
    "anime": f"anime style illustration of {SCENE}, clean cel shading, vibrant colors",
    "oil-painting": f"an impressionist oil painting of {SCENE}, thick brush strokes, rich colors",
    "ink-sketch": f"a pen and ink architectural sketch of {SCENE}, black ink lines and light gray wash on white paper",
    "winter": f"a photograph of {SCENE} in winter, covered in snow, frozen pond, overcast sky",
    "cyberpunk-night": f"a cyberpunk night scene of {SCENE}, neon lights, rain reflections, cinematic",
}


def main():
    seed, size = 190, 1024
    OUT.mkdir(parents=True, exist_ok=True)
    guide = K.load_guide(ROOT / "kaist.jpg", size, 100, 200)
    guide.save(OUT / "guide-canny-100-200.png")
    pipe = K.load_pipeline(K.CONTROLNET)
    torch.cuda.reset_peak_memory_stats()
    images, meta = {}, {}
    for name, prompt in STYLES.items():
        t0 = time.monotonic()
        image = K.generate(pipe, guide, prompt, seed, K.DEFAULTS["steps"], K.DEFAULTS["cfg"], STRENGTH,
                           K.DEFAULTS["control_end"])
        K.save_image(image, OUT / f"{name}-seed{seed}.png", {"prompt": prompt, "seed": seed, "strength": STRENGTH,
                                                             "checkpoint": str(K.CONTROLNET)})
        images[name] = image
        meta[name] = {"prompt": prompt, "seconds": round(time.monotonic() - t0, 1)}
        print(name, meta[name]["seconds"], "s", flush=True)
    tile_w, tile_h = 384, 512
    sheet = Image.new("RGB", (4 * tile_w, 2 * (tile_h + 20)), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    cells = [("kaist.jpg (photo, reference only)", Image.open(ROOT / "kaist.jpg").convert("RGB")),
             ("guide: Canny 100/200", guide)] + list(images.items())
    for i, (label, img) in enumerate(cells):
        x, y = (i % 4) * tile_w, (i // 4) * (tile_h + 20)
        thumb = img.copy()
        thumb.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x, y + 20))
        draw.text((x + 4, y + 4), label, fill=(255, 220, 120))
    sheet.save(OUT / "contact_sheet.png")
    meta["_run"] = {"seed": seed, "strength": STRENGTH, "steps": K.DEFAULTS["steps"], "cfg": K.DEFAULTS["cfg"],
                    "control_end": K.DEFAULTS["control_end"], "size": list(guide.size),
                    "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (OUT / "settings.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta["_run"]))


if __name__ == "__main__":
    main()
