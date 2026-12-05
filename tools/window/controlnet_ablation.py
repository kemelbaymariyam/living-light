"""Why the window's detail passes need the team ControlNet: the same window three ways, measured and rendered.

    A  the SDXL painting (704 x 1408) only upscaled x4 with Lanczos: no new detail
    B  the two detail passes (x2 at strength 0.50, x4 at 0.45, colour lock on) WITHOUT the ControlNet
    C  the same two passes WITH the team ControlNet on the window's own edges (scale 0.8): the recipe used

Everything else is identical (prompt, seeds, strengths, tiles, colour lock). The window is regenerated from text with
tools/window/sdxl_window.py (seed 3), because the original 704 x 1408 painting was not kept.

Measures, on the x4 results (lines compared at 1408 x 2816, 3 px tolerance):
    lead kept      share of the guide's lines (Canny of the SDXL painting) that are still lines in the result
    new lines      share of the result's lines that are not in the guide (invented or shifted lead)
    detail         mean |Laplacian| of the result relative to A (fine detail added)
    drift          mean colour change from A after a 16-px blur (how far panes and composition moved)
Then each result is turned into glass (kaist_light_asset.py --lead paint) and the 12:30 floor pool is rendered.

    python tools/window/controlnet_ablation.py            # ~15 min on one A100 (after the first run, cached)
Outputs: outputs/kaist-glass/ablation/{metrics.json, fig_controlnet_ablation.jpg, ...}
"""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdxl_window as SW                                          # noqa: E402

ROOT = SW.ROOT
OUT = ROOT / "outputs" / "kaist-glass" / "ablation"
CROP = "248,522,2548,5632"           # the final window's crop (w/h 0.45, the 2.115 x 4.70 m opening)
FONTS = ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",     # the font of the committed figure
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf")


def label_font(size):
    """The first bold sans font this machine has (only the figure's labels depend on it), else Pillow's own."""
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def generate():
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / "church-s3.png"
    smp = None
    if not base.exists():
        smp = SW.Sampler()
        lat =smp.joint(SW.torch.zeros(1, 4, 176, 88, device="cuda"), f"{SW.TEXT_THEMES['church']}, {SW.TEXT_TAIL}",
                        SW.TEXT_NEG, [(0, 0)], (176, 88), 3, steps=30, cfg=6.5, strength=1.0)
        smp.decode(lat).save(base)
    guide = SW.own_guide(base)
    a = OUT / "A-x4.png"
    if not a.exists():
        Image.open(base).resize((2816, 5632), Image.LANCZOS).save(a)
    for tag, cn in (("B", 0.0), ("C", 0.8)):
        x2, x4 = OUT / f"{tag}-x2.png", OUT / f"{tag}-x4.png"
        if not x4.exists():
            smp = smp or SW.Sampler()
            SW.cmd_hires(SimpleNamespace(image=str(base), guide=str(guide), strength=0.50, cn_scale=cn, gain=0.5,
                                         seed=5, out=str(x2)), smp)
            SW.cmd_hires(SimpleNamespace(image=str(x2), guide=str(guide), strength=0.45, cn_scale=cn, gain=0.5,
                                         seed=5, out=str(x4)), smp)
    return base, guide


def lines(img):
    return SW.edges(img.resize((1408, 2816), Image.LANCZOS), 100, 200, 30)


def metrics(guide):
    g = np.asarray(Image.open(guide).convert("L").resize((1408, 2816), Image.NEAREST)) > 127
    near_g = ndimage.binary_dilation(g, iterations=3)
    A = np.asarray(Image.open(OUT / "A-x4.png").convert("RGB"), np.float32)
    lapA = np.abs(ndimage.laplace(A.mean(-1))).mean()
    blurA = ndimage.gaussian_filter(A, (16, 16, 0))
    out = {}
    for tag in "ABC":
        im = Image.open(OUT / f"{tag}-x4.png").convert("RGB")
        e = lines(im)
        near_e = ndimage.binary_dilation(e, iterations=3)
        X = np.asarray(im, np.float32)
        out[tag] = {"lead_kept": float((g & near_e).sum() / g.sum()),
                    "new_lines": float((e & ~near_g).sum() / max(1, e.sum())),
                    "detail_vs_A": float(np.abs(ndimage.laplace(X.mean(-1))).mean() / lapA),
                    "drift_vs_A": float(np.abs(ndimage.gaussian_filter(X, (16, 16, 0)) - blurA).mean())}
    return out


def glass_and_light():
    for tag in "ABC":
        d = f"ablation_{tag}"
        if not (ROOT / "outputs/v2/glass" / d / "glass_rgba.png").exists():
            subprocess.run([sys.executable, str(ROOT / "tools/window/kaist_light_asset.py"), "--project", str(ROOT),
                            "--lead", "paint", "--art", str(OUT / f"{tag}-x4.png"), "--design", d, "--crop", CROP],
                           check=True, stdout=subprocess.DEVNULL)
        r = ROOT / "outputs/v2/renders" / d / "t12p50_cinematic.png"
        if not r.exists():
            subprocess.run([sys.executable, str(ROOT / "src/v2/render2.py"), "--design", d, "--times", "12.5",
                            "--width", "1920"], check=True, stdout=subprocess.DEVNULL)


def figure(m):
    """Window crops (the lower figure's face and hands) with the measures. The 12:30 floor pools are rendered too
    (outputs/v2/renders/ablation_*/) but at the camera's distance they look alike, so they are not in the figure."""
    fs = label_font(34)
    names = {"A": "A  SDXL only (x4 upscale)", "B": "B  detail passes, no ControlNet",
             "C": "C  detail passes + our ControlNet"}
    box = (940, 3300, 1800, 4160)
    tiles = []
    for t in "ABC":
        a = Image.open(OUT / f"{t}-x4.png").convert("RGB").crop(box).resize((640, 640), Image.LANCZOS)
        c = Image.new("RGB", (640, 64 + 640 + 104), "white")
        d = ImageDraw.Draw(c)
        d.text((4, 12), names[t], font=fs, fill=(20, 20, 20))
        c.paste(a, (0, 64))
        k = m[t]
        d.text((4, 64 + 640 + 10), f"lead kept {100 * k['lead_kept']:.0f}%   new lines {100 * k['new_lines']:.0f}%",
               font=fs, fill=(20, 20, 20))
        d.text((4, 64 + 640 + 56), f"detail x{k['detail_vs_A']:.1f}   drift {k['drift_vs_A']:.1f}", font=fs,
               fill=(90, 90, 90))
        tiles.append(c)
    fig = Image.new("RGB", (3 * 640 + 2 * 24, tiles[0].height), "white")
    for i, c in enumerate(tiles):
        fig.paste(c, (i * 664, 0))
    fig.save(OUT / "fig_controlnet_ablation.jpg", quality=90)
    return OUT / "fig_controlnet_ablation.jpg"


if __name__ == "__main__":
    if "--generate-only" in sys.argv:            # child process: SDXL + ControlNet, freed on exit
        generate()
        sys.exit(0)
    # generate in a separate process so the GPU memory of SDXL + ControlNet (~15 GB) is released before the
    # light renders below start (on a 20 GB GPU they would not fit side by side)
    subprocess.run([sys.executable, __file__, "--generate-only"], check=True)
    base, guide = OUT / "church-s3.png", OUT / "church-s3-guide.png"
    m = metrics(guide)
    glass_and_light()
    (OUT / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m, indent=1))
    print(figure(m))
