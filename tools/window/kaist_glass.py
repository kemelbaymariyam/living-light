"""KAIST stained-glass windows: SDXL base + team line/sketch ControlNet on Canny edges of two given images.

    guide   Canny (100/200) of the stained-glass window photo (lead lines, arch, frame) with its glass-texture specks
            removed (small connected components), and Canny of the KAIST logo set into the central medallion (the
            window's own lines are cleared behind it). Classical image processing only; no drawing.
    gen     SDXL base 1.0 from noise, team ControlNet on the guide, one prompt per theme; several seeds.

    .venv/bin/python -I scripts/kaist_glass.py guide
    .venv/bin/python -I scripts/kaist_glass.py gen --themes autumn --seeds 1 2 3 4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import campus_grand_zoom as G                                          # noqa: E402
import grand_zoom_cn as C                                              # noqa: E402

OUT = ROOT / "outputs/kaist-glass"
WIN = ROOT / "assets/glass/window_photo.png"
LOGO = ROOT / "assets/glass/kaist_logo.png"
SIZE = (704, 1408)                      # an SDXL training size with the window's 1:2 aspect
CROP = (150, 30, 830, 1390)             # window photo: arch, glass, frame and sill (x0, y0, x1, y1)
LOGO_CENTRE = (490, 700)                # in the photo: the central flower medallion
LOGO_WIDTH = 440                        # photo px

TAIL = ("heavy black lead came between every piece of glass, backlit by brilliant light, luminous, richly saturated "
        "jewel-toned glass, intricate, masterpiece, sharp detail, set in a dark stone wall of a dim chapel at night")
THEMES = {
    "spring": "pink cherry blossom glass, soft rose and white petals, fresh leaf green, pale sky blue",
    "summer": "emerald and jade green leaves, bright sunny gold, turquoise sky glass",
    "autumn": "golden ginkgo and red maple leaves, amber, ruby and honey gold glass, deep cobalt accents",
    "winter": "icy pale blue and silver white glass, snowflakes, frosted white, deep navy night",
    "ink": "black, grey and white glass like an East Asian ink wash painting, a few vermilion accents",
    "zombie": "sickly acid green, rust orange and dried blood red glass, cracked and broken glass, a spooky moon",
    "cyberpunk": "neon magenta, electric cyan and violet glass, glowing circuit patterns, dark night",
    "fantasy": "glowing violet and gold glass, stars and two moons, sparkling magical light",
}
NEG = ("grey wall, bright wall, daylight room, blurry, out of focus, washed out, grey, desaturated, flat, watermark, signature, photograph of a building, "
       "people, faces, hands, low contrast, jpeg artifacts, noise, letters, text, words")


def prompt(theme):
    return f"a magnificent stained glass window, {THEMES[theme]}, {TAIL}"


def cmd_guide(a):
    OUT.mkdir(parents=True, exist_ok=True)
    win = Image.open(WIN).convert("RGB")
    e = np.asarray(C.edges(win, 100, 200))[..., 0] > 0
    lab, n = ndimage.label(e, structure=np.ones((3, 3)))
    sizes = ndimage.sum(e, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.where(sizes >= a.min_len)[0])            # glass-texture specks out, lead lines in
    logo = Image.open(LOGO).convert("RGB")
    le = np.asarray(C.edges(logo, 100, 200))[..., 0] > 0
    ys, xs = np.where(le)
    le = le[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = LOGO_WIDTH / le.shape[1]
    lw, lh = LOGO_WIDTH, int(round(le.shape[0] * s))
    lim = np.asarray(Image.fromarray((le * 255).astype(np.uint8)).resize((lw, lh), Image.BILINEAR)) > 60
    x0, y0 = LOGO_CENTRE[0] - lw // 2, LOGO_CENTRE[1] - lh // 2
    pad = a.clear_pad
    if a.logo:                                                          # optional; the window alone by default
        keep[y0 - pad:y0 + lh + pad, x0 - pad:x0 + lw + pad] = False     # the window's own lines cleared behind it
        keep[y0:y0 + lh, x0:x0 + lw] |= lim
    g = Image.fromarray((keep * 255).astype(np.uint8)).crop(CROP).resize(SIZE, Image.BILINEAR)
    g = Image.fromarray(((np.asarray(g) > 50) * 255).astype(np.uint8)).convert("RGB")
    g.save(OUT / "guide.png")
    G.write_json(OUT / "guide.json", {
        "sources": {"window": WIN.name, "logo": LOGO.name}, "canny": [100, 200], "min_component_px": a.min_len,
        "logo": bool(a.logo), "logo_centre_px": LOGO_CENTRE, "logo_width_px": LOGO_WIDTH, "clear_pad_px": pad, "crop": CROP,
        "size": SIZE, "note": "classical image processing only (Canny, connected components, resize)"})
    print("guide", g.size, int(keep.sum()), "edge px", flush=True)


def cmd_gen(a):
    guide = Image.open(OUT / "guide.png").convert("RGB")
    smp = C.CNSampler()
    W, H = SIZE
    for theme in a.themes:
        for seed in a.seeds:
            f = OUT / f"{theme}-s{seed}.png"
            if f.exists() and not a.force:
                continue
            t0 = time.time()
            z = smp.run_cn(prompt(theme), NEG, seed, torch.zeros(1, 4, H // 8, W // 8, device="cuda"), 1.0,
                           control=guide, cn_scale=a.cn_scale,
                           cn_end=a.cn_end, steps=a.steps, cfg=a.cfg)
            smp.decode(z).save(f)
            G.write_json(f.with_suffix(".json"), {"theme": theme, "seed": seed, "prompt": prompt(theme),
                                                  "negative": NEG, "cn_scale": a.cn_scale, "cn_end": a.cn_end,
                                                  "steps": a.steps, "cfg": a.cfg, "controlnet": str(C.CN_DIR.name),
                                                  "elapsed_seconds": round(time.time() - t0, 1)})
            print(f.name, f"{time.time() - t0:.0f}s", flush=True)


# windows from text alone: no photo, no edge map, no ControlNet (cn_scale 0). The lead lines are later taken
# from the generated image itself (glass_lead.py --src)
TEXT_TAIL = ("front view of one single tall stained glass window with a round arched top, the window fills the whole "
             "image, heavy black lead came between every piece of glass, backlit by bright daylight, luminous jewel-"
             "toned glass, flat and symmetrical, intricate, masterpiece, sharp detail")
TEXT_THEMES = {
    "church": "a gothic church window: saints and angels in flowing robes under arches, a dove and rays of light, "
              "deep ruby red, cobalt blue, emerald green and gold glass",
}
TEXT_TAIL_THEME = {}
TEXT_NEG_THEME = {}
TEXT_NEG = ("wall, stone, brick, room, interior, floor, curtains, perspective, tilted, cropped, two windows, multiple "
            "windows, photo frame, blurry, out of focus, low contrast, watermark, signature, text, letters, words")


def cmd_gen_text(a):
    from PIL import Image as _I
    smp = C.CNSampler()
    W, H = SIZE
    black = _I.new("RGB", (W, H))
    for theme in a.themes:
        for seed in a.seeds:
            f = OUT / "text" / f"{theme}-s{seed}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            prompt = f"{TEXT_THEMES[theme]}, {TEXT_TAIL_THEME.get(theme, TEXT_TAIL)}"
            t0 = time.time()
            neg = TEXT_NEG_THEME.get(theme, "") + TEXT_NEG
            z = smp.run_cn(prompt, neg, seed, torch.zeros(1, 4, H // 8, W // 8, device="cuda"), 1.0,
                           control=black, cn_scale=0.0, cn_end=0.0, steps=a.steps, cfg=a.cfg)
            smp.decode(z).save(f)
            G.write_json(f.with_suffix(".json"), {"theme": theme, "seed": seed, "prompt": prompt, "negative": neg,
                                                  "controlnet": None, "photo": None, "steps": a.steps, "cfg": a.cfg})
            print(f.name, f"{time.time() - t0:.0f}s", flush=True)


RECOLOR_SUBJECT = {
    "church": "a gothic church window: the Madonna in flowing robes with a golden halo and rays of light",
}
PALETTES = {
    "winter": "icy pale blue and silver white glass, frosted white, deep navy",
    "autumn": "amber, ruby red, honey gold and burnt orange glass, deep cobalt accents",
    "cyberpunk": "neon magenta, electric cyan and violet glass, glowing, dark night",
    "ink": "black, grey and white glass like an East Asian ink wash painting, a few vermilion accents",
}


def own_guide(src_path, min_len=30):
    """ControlNet guide from a generated window's own edges (our output, no photo): Canny 100/200 at the SDXL size,
    specks under min_len px removed. Saved next to the recolours as <name>-guide.png."""
    src = Image.open(src_path).convert("RGB").resize(SIZE, Image.LANCZOS)
    e = np.asarray(C.edges(src, 100, 200))[..., 0] > 0
    lab, n = ndimage.label(e, structure=np.ones((3, 3)))
    sizes = ndimage.sum(e, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.where(sizes >= min_len)[0])
    out = OUT / "text" / "recolor"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{Path(src_path).stem}-guide.png"
    Image.fromarray((keep * 255).astype(np.uint8)).convert("RGB").save(f)
    return f


def cmd_own_guide(a):
    for s_ in a.images:
        print(own_guide(s_, a.min_len), flush=True)


def cmd_recolor(a):
    """Repaint a generated window in other colours: Canny edges of the generated window itself (our own output,
    no photo) as the team ControlNet's condition, SDXL from noise, one prompt per palette."""
    src = Image.open(a.src).convert("RGB").resize(SIZE, Image.LANCZOS)
    e = np.asarray(C.edges(src, 100, 200))[..., 0] > 0
    lab, n = ndimage.label(e, structure=np.ones((3, 3)))
    sizes = ndimage.sum(e, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.where(sizes >= a.min_len)[0])
    guide = Image.fromarray((keep * 255).astype(np.uint8)).convert("RGB")
    stem = Path(a.src).stem
    out = OUT / "text" / "recolor"
    out.mkdir(parents=True, exist_ok=True)
    guide.save(out / f"{stem}-guide.png")
    smp = C.CNSampler()
    W, H = SIZE
    for pal in a.palettes:
        for seed in a.seeds:
            f = out / f"{stem}-{pal}-s{seed}.png"
            prompt = f"{RECOLOR_SUBJECT[a.subject]}, {PALETTES[pal]}, {TEXT_TAIL}"
            t0 = time.time()
            z = smp.run_cn(prompt, TEXT_NEG, seed, torch.zeros(1, 4, H // 8, W // 8, device="cuda"), 1.0,
                           control=guide, cn_scale=a.cn_scale, cn_end=0.9, steps=30, cfg=6.5)
            smp.decode(z).save(f)
            G.write_json(f.with_suffix(".json"), {"source": Path(a.src).name, "palette": pal, "seed": seed,
                                                  "prompt": prompt, "cn_scale": a.cn_scale,
                                                  "guide": "Canny 100/200 of the generated window, specks < "
                                                           f"{a.min_len} px removed"})
            print(f.name, f"{time.time() - t0:.0f}s", flush=True)


def cmd_letters(a):
    """Zoomed lettering pass on the KAIST medallion: the logo box (+ margin) is cropped from a generated window and
    upscaled ~2.5x, SDEdit inside the letters' area with the ControlNet on the guide's own logo edges (Canny of the
    logo) plus the crop's lines around it, then blended back with a soft mask."""
    meta = json.loads((OUT / "guide.json").read_text())
    guide = np.asarray(Image.open(OUT / "guide.png").convert("L")) > 127
    sx, sy = SIZE[0] / (CROP[2] - CROP[0]), SIZE[1] / (CROP[3] - CROP[1])
    lw = LOGO_WIDTH
    logo = Image.open(LOGO).convert("RGB")
    le = np.asarray(C.edges(logo, 100, 200))[..., 0] > 0
    ys, xs = np.where(le)
    lh = int(round((ys.max() - ys.min() + 1) * lw / (xs.max() - xs.min() + 1)))
    x0 = (LOGO_CENTRE[0] - lw / 2 - CROP[0]) * sx
    y0 = (LOGO_CENTRE[1] - lh / 2 - CROP[1]) * sy
    x1, y1 = x0 + lw * sx, y0 + lh * sy
    m = 30
    box = (int(x0 - m), int(y0 - m), int(x1 + m), int(y1 + m))
    smp = C.CNSampler()
    for f in a.images:
        img = Image.open(f).convert("RGB")
        crop = img.crop(box)
        k = a.scale
        cw, ch = int(round(crop.width * k / 8)) * 8, int(round(crop.height * k / 8)) * 8
        init = crop.resize((cw, ch), Image.LANCZOS)
        g = Image.fromarray((guide[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8)).resize((cw, ch),
                                                                                              Image.BILINEAR)
        gl = np.asarray(g) > 60
        inner = np.zeros((ch, cw), bool)
        inner[int(m * ch / crop.height):ch - int(m * ch / crop.height), int(m * cw / crop.width):cw - int(m * cw / crop.width)] = True
        soft = np.clip(ndimage.gaussian_filter(inner.astype(np.float32), 10) * 1.4, 0, 1)
        edges = np.asarray(C.edges(init))[..., 0] > 0
        lines = (gl & inner) | (edges & ~ndimage.binary_dilation(inner, iterations=6))
        ctl = Image.fromarray((lines * 255).astype(np.uint8)).convert("RGB")
        smap = torch.from_numpy(np.ascontiguousarray((soft * a.strength)[4::8, 4::8]))[None, None].cuda()
        lock = torch.from_numpy(np.ascontiguousarray((1 - soft)[4::8, 4::8]))[None, None].cuda()
        theme = json.loads(Path(f).with_suffix(".json").read_text())["theme"]
        p = ("close-up of a stained glass panel: the letters KAIST in bold solid deep blue glass, each letter one "
             f"piece of glass outlined by black lead came, a curved blue glass swoosh below, {THEMES[theme]}, backlit, "
             "luminous, sharp clean letter shapes")
        z = smp.run_cn(p, NEG, a.seed, smp.encode(init), smap, control=ctl, cn_scale=1.0, cn_end=0.9,
                       steps=30, cfg=6.0, gain=0.5, lock_until=0.6, lock=lock)
        out = smp.decode(z)
        back = np.asarray(out.resize(crop.size, Image.LANCZOS), np.float32)
        al = np.asarray(Image.fromarray((soft * 255).astype(np.uint8)).resize(crop.size, Image.BILINEAR),
                        np.float32)[..., None] / 255
        arr = np.asarray(img, np.float32).copy()
        arr[box[1]:box[3], box[0]:box[2]] = arr[box[1]:box[3], box[0]:box[2]] * (1 - al) + back * al
        res = Path(f).with_name(Path(f).stem + "-L.png")
        Image.fromarray(arr.clip(0, 255).round().astype(np.uint8)).save(res)
        print(res.name, flush=True)


# ------------------------------------------------------------------------------------------- the chapel assets

def _sampler():
    import campus_panorama_cn as CP
    return CP.PanoSampler()


def cmd_emblem(a):
    """The KAIST logo as its own stained-glass panel: SDXL + team ControlNet on the Canny edges of the logo only
    (centred on a 1344 x 768 canvas, an SDXL training size)."""
    logo = Image.open(LOGO).convert("RGB")
    le = np.asarray(C.edges(logo, 100, 200))[..., 0] > 0
    ys, xs = np.where(le)
    le = le[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    W, H = 1344, 768
    lw = int(W * 0.78)
    lh = int(round(le.shape[0] * lw / le.shape[1]))
    lim = np.asarray(Image.fromarray((le * 255).astype(np.uint8)).resize((lw, lh), Image.BILINEAR)) > 60
    g = np.zeros((H, W), bool)
    y0, x0 = (H - lh) // 2, (W - lw) // 2
    g[y0:y0 + lh, x0:x0 + lw] = lim
    guide = Image.fromarray((g * 255).astype(np.uint8)).convert("RGB")
    guide.save(OUT / "emblem-guide.png")
    smp = C.CNSampler()
    p = ("a stained glass panel: the letters KAIST in bold solid deep cobalt blue glass, each letter one piece of "
         "glass outlined by black lead came, a curved sky blue glass swoosh below the letters, background of pale "
         "white and ivory glass panes, backlit by brilliant light, luminous, sharp clean letter shapes, masterpiece")
    for seed in a.seeds:
        z = smp.run_cn(p, NEG.replace(", letters, text, words", ""), seed,
                       torch.zeros(1, 4, H // 8, W // 8, device="cuda"), 1.0, control=guide,
                       cn_scale=1.0, cn_end=0.9, steps=30, cfg=6.0)
        smp.decode(z).save(OUT / f"emblem-s{seed}.png")
        print(f"emblem-s{seed}.png", flush=True)


TEX_SIZE = {"wall": (4096, 1536), "floor": (2048, 2048), "chapel_wall": (4096, 1024), "chapel_floor": (1152, 2048),
            "chapel_vault": (2048, 1536), "chapel_fresco": (12288, 1024), "chapel_fresco_test": (3072, 1024),
            "chapel_stone": (1024, 1024), "altar_frontal": (1024, 640), "altar_linen": (1024, 512),
            "bronze": (1024, 1024)}
CIRCULAR = {"wall", "chapel_fresco", "chapel_fresco_test"}         # wraps round the room without a seam
_FRESCO = ("a faded medieval fresco covering a chapel wall, flat frontal view, warm ochre plaster painted with "
           "thin red double lines imitating stone blocks, a small red and blue flower in each block, a painted red "
           "curtain with soft folds along the bottom, a narrow blue and gold ornamental frieze along the top, aged "
           "cracked plaster, even soft light")
TEX = {
    "altar_frontal": ("an embroidered altar frontal cloth filling the entire frame edge to edge, deep crimson velvet, "
                      "one large gold embroidered cross exactly in the centre, a symmetrical gold border all around, "
                      "a gold fringe along the bottom edge, flat front view, even soft light, highly detailed textile"),
    "altar_linen": ("a plain white linen altar cloth with a fine lace edge, seen flat from directly above, even soft "
                    "light, highly detailed fabric texture, no objects, no text"),
    "bronze": ("an aged bronze metal surface with dark brown patina and worn golden highlights, seen flat, even soft "
               "light, highly detailed seamless metal texture, no objects, no text"),
    "chapel_fresco": _FRESCO, "chapel_fresco_test": _FRESCO,
    "chapel_stone": ("a flat surface of smooth dressed pale limestone, fine sandy grain, subtle warm ivory and grey "
                     "tones, soft weathering, seen straight on, even soft light, highly detailed seamless texture"),
    "chapel_wall": ("the inside wall of a small romanesque chapel: pale limewashed limestone ashlar blocks in even "
                    "courses, soft warm ivory and grey, faint traces of old painted ornament, frontal orthographic "
                    "view, even soft light, highly detailed texture, no windows, no doors, no people"),
    "chapel_floor": ("the stone floor of an old chapel seen from directly above: large worn limestone flagstones in "
                     "warm grey and pale ochre, smooth polished paths, fine cracks, orthographic, even soft light, "
                     "highly detailed texture, no furniture, no people"),
    "chapel_vault": ("a medieval fresco painted on a chapel ceiling, seen flat: a deep ultramarine blue sky "
                     "scattered with small gilded eight-pointed stars, thin red and gold ornamental borders, aged "
                     "plaster with soft cracks, even soft light, highly detailed texture, no figures, no text"),
    "wall": ("an old cathedral interior wall of large warm limestone blocks, finely carved gothic stone ornament "
             "bands, weathered masonry with subtle cracks and patina, frontal orthographic view, even soft light, "
             "highly detailed texture, no windows, no doors, no people"),
    "floor": ("an old cathedral floor of large polished stone slabs in warm grey and ochre, worn smooth, subtle "
              "inlaid patterns, seen from directly above, orthographic, even soft light, highly detailed texture, "
              "no furniture, no people"),
}


NEG = {k: "window, door, arch, column, people, figure, face, text, letters, watermark, blurry, perspective, "
          "vanishing point, photo frame" for k in ("chapel_fresco", "chapel_fresco_test")}
NEG["altar_frontal"] = ("two crosses, several crosses, background, table, floor, wall, tilted, folded, shadow, people, "
                        "figure, face, text, letters, watermark, blurry, perspective")
NEG["altar_linen"] = "objects, candles, people, text, watermark, blurry, perspective, table edge"
NEG["bronze"] = "objects, people, text, watermark, blurry, perspective, rust holes"
NEG["chapel_stone"] = "joints, mortar, bricks, blocks, cracks, holes, window, text, watermark, blurry, perspective"


def cmd_texture(a):
    """Wide wall and floor paintings for the chapel: one joint MultiDiffusion pass each (1024 windows); the wall
    wraps around horizontally so it can run along all three walls without a seam."""
    smp = _sampler()
    for name in a.names:
        W, Hh = TEX_SIZE[name]
        th, tw = min(128, Hh // 8), min(128, W // 8)        # small textures: one window covers them
        import campus_panorama_cn as CP
        ys = CP.starts(Hh // 8, th, 96)
        xs = CP.starts(W // 8, tw, 96) if name not in CIRCULAR else \
            [round(k * (W // 8) / int(np.ceil((W // 8) / 96))) for k in range(int(np.ceil((W // 8) / 96)))]
        origins = [(y, x) for y in ys for x in xs]
        known = torch.zeros(1, 4, Hh // 8, W // 8, device="cuda")
        lat = smp.joint(known, [TEX[name]] * len(origins), origins, win=(th, tw), seed=a.seed, steps=30, cfg=6.0,
                        strength_map=torch.ones(Hh // 8, W // 8),
                        negative=NEG.get(name, "window, door, people, text, watermark, blurry, perspective, "
                                                     "vanishing point"),
                        circular=(name in CIRCULAR))
        img = smp.decode_cyclic(lat) if name in CIRCULAR else smp.decode(lat)
        img.save(OUT / f"tex-{name}{a.suffix}.jpg", quality=92)
        print(f"tex-{name}.jpg", img.size, flush=True)


def cmd_upscale(a):
    """2x pass for the chosen windows: Lanczos + unsharp, then joint SDEdit (strength a.strength) with 1024 windows
    and the team ControlNet on the upscaled picture's own lines."""
    import campus_panorama_cn as CP
    from PIL import ImageFilter
    smp = _sampler()
    for f in a.images:
        src = Image.open(f).convert("RGB")
        theme = json.loads(Path(f).with_suffix(".json").read_text())["theme"]
        big0 = src.resize((src.width * 2, src.height * 2), Image.LANCZOS)
        big = big0.filter(ImageFilter.UnsharpMask(radius=4, percent=80, threshold=2))
        W, H = big.size
        th = tw = 128
        origins = [(y, x) for y in CP.starts(H // 8, th, 96) for x in CP.starts(W // 8, tw, 96)]
        lat = smp.joint(smp.encode(big), [prompt(theme)] * len(origins), origins, win=(th, tw), seed=a.seed,
                        steps=30, cfg=6.0, strength_map=torch.full((H // 8, W // 8), a.strength), negative=NEG,
                        control=C.edges(big0), cn_scale=0.8, cn_end=0.8, gain=0.5, lock_until=0.7)
        out = Path(f).with_name(Path(f).stem + "-2x.png")
        smp.decode(lat).save(out)
        print(out.name, flush=True)


PAINT = {
    "church": ("every face, hand and robe hand-painted in fine grisaille detail, soft folds of drapery, a glowing "
               "golden halo, rippled antique glass texture with seeds and streaks"),
    "winter": ("every glass pane hand-painted in fine detail: delicate frost ferns, crystalline ice feathers, tiny "
               "six-pointed snowflakes, silvery grisaille brushwork, rippled antique glass texture with seeds and "
               "streaks"),
}


def cmd_hires(a):
    """Paint inside the panes at a higher resolution: Lanczos x2 (+ unsharp), then one joint SDEdit pass with 1024
    windows; the team ControlNet holds the lead lines (the Canny guide of the window photo, resized), the low-pass
    lock keeps each pane's colour, and the prompt asks for painted detail inside every pane."""
    import campus_panorama_cn as CP
    from PIL import ImageFilter
    src = Image.open(a.image).convert("RGB")
    if abs(src.width / src.height - SIZE[0] / SIZE[1]) > 0.02:
        # the first windows came out at the sampler's default 1536 x 960 (a bug, fixed in gen): bring the picked
        # one back to the window's own shape, exactly as it was shown and chosen; this pass repaints it at that shape
        src = src.resize(SIZE, Image.LANCZOS)
    theme = a.theme
    big0 = src.resize((src.width * 2, src.height * 2), Image.LANCZOS)
    big = big0.filter(ImageFilter.UnsharpMask(radius=4, percent=70, threshold=2))
    W, H = big.size
    guide_path = Path(a.guide) if a.guide else OUT / "guide.png"
    g = np.asarray(Image.open(guide_path).convert("L").resize((W, H), Image.NEAREST)) > 127
    if a.thin:                                   # nearest upscaling thickens the 1 px guide; thin it back a little
        g = ndimage.binary_erosion(g, iterations=a.thin) | (g & ~ndimage.binary_erosion(g, iterations=1)
                                                             & (ndimage.uniform_filter(g.astype(np.float32), 3) < 0.4))
    ctl = Image.fromarray((g * 255).astype(np.uint8)).convert("RGB")
    th = tw = 128
    origins = [(y, x) for y in CP.starts(H // 8, th, 96) for x in CP.starts(W // 8, tw, 96)]
    if theme in TEXT_THEMES:          # windows from text: their own prompt, tail and negative (no photo anywhere)
        p = f"{TEXT_THEMES[theme]}, {PAINT.get(theme, '')}, {TEXT_TAIL}"
        neg = TEXT_NEG
    else:
        p = f"a stained glass window, {THEMES[theme]}, {PAINT.get(theme, '')}, {TAIL}"
        neg = NEG
    smp = _sampler()
    t0 = time.time()
    lat = smp.joint(smp.encode(big), [p] * len(origins), origins, win=(th, tw), seed=a.seed, steps=30, cfg=6.0,
                    strength_map=torch.full((H // 8, W // 8), a.strength), negative=neg, control=ctl,
                    cn_scale=a.cn_scale, cn_end=0.8, gain=a.gain, lock_until=0.7, sigma=2.0)
    out = Path(a.out) if a.out else Path(a.image).with_name(Path(a.image).stem + f"-x{W // SIZE[0]}.png")
    smp.decode(lat).save(out)
    G.write_json(out.with_suffix(".json"), {"source": Path(a.image).name, "theme": theme, "size": [W, H],
                                            "prompt": p, "strength": a.strength, "cn_scale": a.cn_scale,
                                            "lock_gain": a.gain, "seed": a.seed, "windows": len(origins), "guide": guide_path.name,
                                            "controlnet": C.CN_DIR.name, "elapsed_seconds": round(time.time() - t0, 1)})
    print(out.name, f"{time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("guide")
    g.add_argument("--min-len", type=int, default=30)
    g.add_argument("--clear-pad", type=int, default=14)
    g.add_argument("--logo", action="store_true", help="set the KAIST logo edges into the medallion (off by default)")
    n = sub.add_parser("gen")
    n.add_argument("--themes", nargs="+", default=["autumn"])
    n.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    n.add_argument("--cn-scale", type=float, default=1.0)
    n.add_argument("--cn-end", type=float, default=0.9)
    n.add_argument("--steps", type=int, default=30)
    n.add_argument("--cfg", type=float, default=6.0)
    n.add_argument("--force", action="store_true")
    gt = sub.add_parser("gen-text")
    gt.add_argument("--themes", nargs="+", default=["church"])
    gt.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    gt.add_argument("--steps", type=int, default=30)
    gt.add_argument("--cfg", type=float, default=6.5)
    og = sub.add_parser("own-guide")
    og.add_argument("images", nargs="+")
    og.add_argument("--min-len", type=int, default=30)
    rc = sub.add_parser("recolor")
    rc.add_argument("src")
    rc.add_argument("--subject", required=True, choices=["church"])
    rc.add_argument("--palettes", nargs="+", default=["winter", "autumn", "cyberpunk", "ink"])
    rc.add_argument("--seeds", type=int, nargs="+", default=[1])
    rc.add_argument("--cn-scale", type=float, default=1.0)
    rc.add_argument("--min-len", type=int, default=30)
    hr = sub.add_parser("hires")
    hr.add_argument("image")
    hr.add_argument("--theme", default="winter")
    hr.add_argument("--strength", type=float, default=0.5)
    hr.add_argument("--cn-scale", type=float, default=0.8)
    hr.add_argument("--gain", type=float, default=0.5)
    hr.add_argument("--thin", type=int, default=0, help="erode the nearest-upscaled guide (0 = keep)")
    hr.add_argument("--seed", type=int, default=5)
    hr.add_argument("--out", default=None)
    hr.add_argument("--guide", default=None, help="ControlNet guide (default: the photo's Canny guide)")
    em = sub.add_parser("emblem")
    em.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    tx = sub.add_parser("texture")
    tx.add_argument("--names", nargs="+", default=["wall", "floor"])
    tx.add_argument("--seed", type=int, default=3)
    tx.add_argument("--suffix", default="")
    up = sub.add_parser("upscale")
    up.add_argument("images", nargs="+")
    up.add_argument("--strength", type=float, default=0.45)
    up.add_argument("--seed", type=int, default=5)
    lt = sub.add_parser("letters")
    lt.add_argument("images", nargs="+")
    lt.add_argument("--scale", type=float, default=2.5)
    lt.add_argument("--strength", type=float, default=0.6)
    lt.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    {"guide": cmd_guide, "gen": cmd_gen, "letters": cmd_letters, "emblem": cmd_emblem,
     "texture": cmd_texture, "gen-text": cmd_gen_text, "recolor": cmd_recolor, "own-guide": cmd_own_guide, "upscale": cmd_upscale, "hires": cmd_hires}[a.cmd](a)


if __name__ == "__main__":
    main()
