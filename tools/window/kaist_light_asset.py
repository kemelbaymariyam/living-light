"""Our generated winter window as a Living Light v2 glass asset (team project kaist-light, a copy of living-light).

Writes outputs/v2/glass/<design>/{glass_rgba.png, glass_surface.png, palette.json} + chosen.json in the copy:
    glass_rgba     rgb = transmittance tau (sRGB-encoded), alpha = glass (1) vs lead came (0)
    glass_surface  r, g = wavy-glass normal (slope / WAVE_AMPL), b = scatter, a = aperture (the round-arched opening)
The transmittance follows Living Light v2's physical split: chromaticity from the painting (c = rgb / max(rgb)),
density from the colour's saturation (pale glass ~0.88, deep pot-metal ~0.42), two air/glass interfaces, plus the
painting's fine mottle; the lead came is the painting's dark lines. The texture covers the glass opening exactly
(its bounding box), which sets the window's width / height in scene2.

    .venv/bin/python -I scripts/kaist_light_asset.py --project /root/team/kaist-light
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[2]      # repository root (this file is tools/window/)
WAVE_AMPL = 0.055


def lin(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True)
    p.add_argument("--art", default=str(ROOT / "outputs/kaist-glass/winter-s2-x4.png"))
    p.add_argument("--mask", default=str(ROOT / "outputs/kaist-glass/glass-mask-art.png"))
    p.add_argument("--design", default="kaist_winter")
    p.add_argument("--width", type=int, default=2048, help="texture width; the painting's crop is 2044 px wide")
    p.add_argument("--border", type=float, default=12.0, help="outer came width all round the opening (texture px)")
    p.add_argument("--came", type=float, default=3.4, help="half width of the came around the guide lines (texture px)")
    p.add_argument("--min-came", type=int, default=150, help="smallest came piece kept (texture px)")
    p.add_argument("--agree", type=int, default=4, help="came kept where dark paint lies within this many px")
    p.add_argument("--clean", type=float, default=5.0, help="pane colour refilled within this distance of the came")
    p.add_argument("--min-line", type=int, default=60, help="guide fragments shorter than this (guide px) are dropped")
    p.add_argument("--min-span", type=int, default=24, help="... or spanning less than this (guide px)")
    p.add_argument("--max-density", type=float, default=1e9, help="guide pixels per px of span above this = speck cluster")
    p.add_argument("--stone-test", action="store_true", help="treat warm grey glass near the edge as stone (off)")
    p.add_argument("--ring", type=float, default=90.0, help="band inside the opening checked for painted stone")
    p.add_argument("--inset", type=int, default=6, help="glass mask erosion (texture px)")
    p.add_argument("--band", type=float, default=30.0,
                   help="border glass band inside the outer came (texture px, 0 = off): a glazier's border strip that "
                        "replaces the painting's ragged rim")
    p.add_argument("--seg", type=float, default=170.0, help="length of the border band's pieces (texture px)")
    p.add_argument("--band-density", type=float, default=0.62,
                   help="transmittance factor of the border glass (deeper pot-metal than the panes)")
    p.add_argument("--lead", choices=["photo", "paint"], default="photo",
                   help="photo: lead from the window photo's skeleton; paint: a window generated from text - its own "
                        "dark lines (lead and painted detail) become opaque, no photo anywhere")
    p.add_argument("--crop", default=None, help="paint mode: x0,y0,x1,y1 in painting px (the painted arch fitted to "
                                                 "the opening; default the whole painting)")
    p.add_argument("--paint-lo", type=float, default=22.0, help="paint mode: sRGB luminance at or below = opaque")
    p.add_argument("--paint-hi", type=float, default=58.0, help="paint mode: at or above = fully glass")
    a = p.parse_args()
    # every size below is given in px of a 1024-wide texture and scaled to the real width
    S = a.width / 1024.0
    for name in ("border", "came", "clean", "ring", "band", "seg"):
        setattr(a, name, getattr(a, name) * S)
    a.inset = int(round(a.inset * S))
    art = Image.open(a.art).convert("RGB")
    if a.lead == "paint":                                           # the generated window fills its image
        k = art.width / 704
        box = tuple(int(v) for v in a.crop.split(",")) if a.crop else (0, 0, art.width, art.height)
    else:
        m = np.asarray(Image.open(a.mask).convert("L")) > 127                 # 704 x 1408 window frame
        k = art.width / m.shape[1]
        ys, xs = np.where(m)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        box = tuple(int(round(v * k)) for v in (x0, y0, x1, y1))
    W = a.width
    H = int(round(W * (box[3] - box[1]) / (box[2] - box[0])))
    rgb = np.asarray(art.crop(box).resize((W, H), Image.LANCZOS), np.float64)
    # aperture: a round arch filling the box (radius = half the width), as the shader's opening
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    r = W / 2
    ap = (yy >= r) | (((xx - r) ** 2 + (yy - r) ** 2) <= r * r)
    # lead came = the painting's dark lines; everything else inside is glass
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    s0 = (rgb.max(-1) - rgb.min(-1)) / np.maximum(rgb.max(-1), 1)
    # lead came from the photo's lead skeleton (scripts/glass_lead.py: black-hat + thinning, one centre line per
    # came), mapped photo -> guide frame (crop + resize) -> painting (x4) -> texture, drawn at an even width
    if a.lead == "paint":
        sk = np.zeros((1, 1), bool)                                # no photo: no skeleton (nothing to load)
    else:
        sk = np.asarray(Image.open(ROOT / "outputs/kaist-glass/lead-skeleton.png").convert("L")) > 127
    def to_tex(py_, px_):
        gx = (px_ - 150) * 704 / 680 * k                                # k: painting px per guide px (4)
        gyy = (py_ - 30) * 1408 / 1360 * k
        return (gx - box[0]) * W / (box[2] - box[0]), (gyy - box[1]) * H / (box[3] - box[1])
    # the skeleton is a chain of photo pixels; scaled up, its pixels would be dots ~3 px apart. Draw every link
    # between 8-neighbours as a sub-pixel line instead, so the came is one continuous centre line
    import cv2
    canvas = np.zeros((H, W), np.uint8)
    py, px = np.where(sk)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        q = sk[np.clip(py + dy, 0, sk.shape[0] - 1), np.clip(px + dx, 0, sk.shape[1] - 1)]
        for y0, x0 in zip(py[q], px[q]):
            ax, ay = to_tex(y0, x0)
            bx, by = to_tex(y0 + dy, x0 + dx)
            cv2.line(canvas, (int(round(ax * 16)), int(round(ay * 16))), (int(round(bx * 16)), int(round(by * 16))),
                     255, 1, cv2.LINE_8, shift=4)
    net = canvas > 0
    # distance from the opening's edge. Pad first: the jambs and the sill lie ON the texture's border, and
    # edt only measures to background pixels inside the array (unpadded, the border came was never drawn there)
    dap = ndimage.distance_transform_edt(np.pad(ap, 1))[1:-1, 1:-1]
    zone = a.border + a.band + 2 * a.came                               # outer came + band + inner came
    if a.band > 0:
        net &= dap >= zone + 16              # the painting's rim lines (and slivers next to the band) go
    dist = ndimage.distance_transform_edt(~net)
    lead = ndimage.gaussian_filter((dist < a.came).astype(np.float64), 0.55 * a.came) > 0.5
    if a.band > 0:
        # inner came of the border band, and cross cames cutting the band into pieces of about --seg px:
        # equal pieces up each jamb, an odd number of voussoir-like pieces round the arch (one centred on the
        # top), equal pieces along the sill, and a mitre at the two bottom corners
        rc = a.border + a.band + a.came
        lead |= np.abs(dap - rc) < a.came
        hj = H - r
        arch = yy < r
        th = np.arctan2(r - yy, xx - r)                                     # pi at the left, 0 at the right
        na = int(round(np.pi * (r - rc) / a.seg)) | 1
        qa = th / (np.pi / na)
        nj = max(1, int(round(hj / a.seg)))
        qj = (H - yy) / (hj / nj)
        ns = max(1, int(round(W / a.seg)))
        qs = xx / (W / ns)
        bottom = (H - yy) < np.minimum(xx, W - xx)
        ra = (r - np.minimum(dap, r - 1))                                   # radius at this depth (px)
        fa = np.abs(qa - np.round(qa)) * (np.pi / na) * ra
        fj = np.abs(qj - np.round(qj)) * (hj / nj)
        fs = np.abs(qs - np.round(qs)) * (W / ns)
        cross = np.where(arch, fa, np.where(bottom, fs, fj)) < a.came
        mitre = (~arch) & (np.abs((H - yy) - np.minimum(xx, W - xx)) < a.came * 1.41)
        lead |= ap & (dap < rc + a.came) & (cross | mitre)
    lead = ndimage.gaussian_filter(lead.astype(np.float64), 0.8 * S) > 0.5
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    # near the came each pane takes the colour of its own nearest interior pixel (SDXL put its painted dark edges
    # a pixel or two off the came): the pane's texture runs up to the lead with no flat strip and no dark rim
    cells, nc = ndimage.label(ap & ~lead)
    band = (ndimage.distance_transform_edt(~lead) < a.clean) & (cells > 0)
    _, (iy, ix) = ndimage.distance_transform_edt(band | lead | ~ap, return_indices=True)
    near = rgb[iy, ix]
    rgb = np.where(band[..., None], ndimage.gaussian_filter(near, (1.0 * S, 1.0 * S, 0)), rgb)
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    band_rgb = None
    if a.band > 0:
        # the band is glass of the window's own deepest blue (a rich pot-metal border), with the painting's
        # fine relief kept faintly so it reads as antique glass, not a flat fill
        s_ = (rgb.max(-1) - rgb.min(-1)) / np.maximum(rgb.max(-1), 1)
        blue = ap & (dap > 120) & (s_ > 0.45) & (rgb[..., 2] > rgb[..., 0] + 50) & (rgb[..., 2] > rgb[..., 1] + 10)
        lb = lum[blue]
        pick = blue & (lum <= np.percentile(lb, 35)) & (lum >= np.percentile(lb, 15))
        band_rgb = np.median(rgb[pick], 0)
        inb = ap & (dap >= a.border - 1) & (dap < a.border + a.band + a.came + 1)
        rel = (lum - ndimage.gaussian_filter(lum, 4 * S)) / max(float(np.median(lum[ap])), 1)
        tex = np.clip(1 + 0.5 * rel, 0.8, 1.2)[..., None]
        rgb = np.where(inb[..., None], np.clip(band_rgb[None, None] * tex, 0, 255), rgb)
        lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    # the stone the painting put inside the opening (warm, grey, near the edge) becomes frame
    edge = dap < a.ring
    s1 = (rgb.max(-1) - rgb.min(-1)) / np.maximum(rgb.max(-1), 1)
    stone = edge & ((rgb[..., 0] - rgb[..., 2]) > 8) & (s1 < 0.40) & (lum > 85)
    stone = ndimage.binary_closing(ndimage.binary_opening(stone, iterations=2), iterations=4)
    if not a.stone_test:
        stone = np.zeros_like(stone)
    # a clean, even outer came all round the opening (a real window's border lead): the painting's ragged rim and
    # the stone it put inside the outline fall under it
    border = ap & (dap < a.border)
    lead = lead | border
    glass = ndimage.gaussian_filter(((~lead) & ap & ~stone).astype(np.float64), 0.7)
    paint_alpha = None
    if a.lead == "paint":
        # the painting's own dark lines are its lead and grisaille: opaque below paint-lo, glass above paint-hi.
        # Measured on the full-resolution painting and area-averaged down, so the edges are anti-aliased
        full = np.asarray(art.crop(box), np.float32)
        fl = 0.2126 * full[..., 0] + 0.7152 * full[..., 1] + 0.0722 * full[..., 2]
        t_ = np.clip((fl - a.paint_lo) / (a.paint_hi - a.paint_lo), 0, 1)
        t_ = t_ * t_ * (3 - 2 * t_)
        paint_alpha = np.asarray(Image.fromarray((t_ * 255).astype(np.uint8)).resize((W, H), Image.BOX),
                                 np.float64) / 255.0
        glass = glass * paint_alpha
    L = lin(rgb)
    mx = L.max(-1, keepdims=True)
    c = L / np.maximum(mx, 1e-4)
    srgb_rgb = rgb / 255.0
    sat = (srgb_rgb.max(-1) - srgb_rgb.min(-1)) / np.maximum(srgb_rgb.max(-1), 1e-3)
    t_peak = 0.88 - (0.88 - 0.42) * sat ** 1.0
    lum_l = L @ np.array([0.2126, 0.7152, 0.0722])
    mottle = np.clip((lum_l / np.maximum(ndimage.gaussian_filter(lum_l, 10 * S), 1e-4)) ** 0.5, 0.7, 1.3)
    tau = np.clip(c * (t_peak * 0.916 * mottle)[..., None], 0, 1) * ap[..., None]
    if band_rgb is not None:
        tau = np.where(inb[..., None], tau * a.band_density, tau)
    rgba = np.dstack([(srgb(tau) * 255 + 0.5).astype(np.uint8), (glass * 255 + 0.5).astype(np.uint8)])
    # surface: gently wavy hand-blown glass from the painting's fine luminance relief; scatter from its texture
    hp = lum_l - ndimage.gaussian_filter(lum_l, 6 * S)
    gy, gx = np.gradient(ndimage.gaussian_filter(hp, 1.5 * S))
    gy, gx = gy * S, gx * S                                              # slopes per 1024-px unit, as before
    s = 0.6 * WAVE_AMPL / max(1e-6, np.percentile(np.hypot(gx, gy), 95))
    nx, ny = np.clip(-gx * s, -WAVE_AMPL, WAVE_AMPL), np.clip(gy * s, -WAVE_AMPL, WAVE_AMPL)
    tex = np.clip(ndimage.gaussian_filter(np.abs(hp), 8 * S) / max(1e-6, np.percentile(np.abs(hp), 95)), 0, 1)
    scat = 0.25 + 0.35 * tex
    surf = np.dstack([((nx * 0.5 / WAVE_AMPL + 0.5) * 255).astype(np.uint8),
                      ((ny * 0.5 / WAVE_AMPL + 0.5) * 255).astype(np.uint8),
                      (scat * 255).astype(np.uint8), (ap * 255).astype(np.uint8)])
    out = Path(a.project) / "outputs" / "v2" / "glass" / a.design
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(out / "glass_rgba.png")
    Image.fromarray(surf, "RGBA").save(out / "glass_surface.png")
    aspect = W / H
    meta = {"design": a.design, "candidate": Path(a.art).stem, "source_art": str(a.art), "crop_box_px": box,
            "texture": [W, H], "aspect_w_over_h": aspect, "aperture": "round arch, radius = width / 2",
            "mean_tau_rgb": [round(float(v), 5) for v in (tau[ap].mean(0))],
            "glass_fraction_of_aperture": float(glass[ap].mean()),
            "lead_source": a.lead, "crop": list(box),
            "border": {"outer_came_px": a.border, "band_px": a.band, "piece_px": a.seg,
                       "band_rgb": None if band_rgb is None else [round(float(v), 1) for v in band_rgb]}}
    json.dump(meta, open(out / "palette.json", "w"), indent=1)
    json.dump({"primary": a.design, "designs": [{"design": a.design, "candidate": Path(a.art).stem}]},
              open(out.parent / "chosen.json", "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
