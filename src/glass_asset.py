"""Living Light - Stage 1c: turn the chosen SDXL painting into a physical asset.

The cartoon owns the geometry; SDXL owns the art. This stage fuses them into
the single object everything downstream uses:

    transmittance tau(x) in [0,1]^3 per pixel, 0 on lead / stone / bar

Because the SDXL window was generated *backlit*, its pixel colour is to good
approximation proportional to (incident light) x (spectral transmittance). We
therefore read transmittance straight off the painting: linearise sRGB, take
the mean inside each authored cell, and rescale so the palest glass in the
window transmits TAU_MAX. Deep cobalt then lands near 2-5 %, pale amber near
50 %, which is what real antique glass does.

The per-cell mean is what carries colour into the room (so the light a cell
casts is one well-defined colour, as it physically must be), while the
painting's within-cell variation is preserved as a multiplicative mottle, so
the projected pools of light inherit the glass's texture.

Outputs in outputs/glass/<design>/ :
    glass_rgba.png        RGB = transmittance, A = opacity   (hi-res)
    glass_rgba_web.png    1024-wide copy for the browser viewer
    window_art.png        the SDXL painting masked to the aperture
    qc_alignment.png      painting with the authored lead lines overlaid
    palette.json          per-cell colour / transmittance / optical depth
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

TAU_MAX = 0.62          # transmittance of the palest glass in the window
TAU_FLOOR = 0.012       # darkest glass still passes a little light
MOTTLE_CLIP = (0.55, 1.65)


def srgb_to_linear(c):
    c = np.asarray(c, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def build(design, candidate, out_root, web_width=1024):
    dd = os.path.join(ROOT, "outputs", "designs", design)
    cells = np.load(os.path.join(dd, "cells.npy"))
    semantic = np.load(os.path.join(dd, "semantic.npy"))
    aperture = cv2.imread(os.path.join(dd, "aperture.png"), 0) > 127
    lead = cv2.imread(os.path.join(dd, "cartoon_lead.png"), 0) > 127
    meta = json.load(open(os.path.join(dd, "cells.json")))
    H, W = cells.shape

    art = cv2.imread(os.path.join(dd, "candidates", candidate + ".png"))
    art = cv2.resize(art, (W, H), interpolation=cv2.INTER_CUBIC)
    art_rgb = cv2.cvtColor(art, cv2.COLOR_BGR2RGB)
    lin = srgb_to_linear(art_rgb)                      # (H, W, 3) linear 0..1

    # ---- per-cell mean of the cell interior (lead bleed eroded away) ----- #
    n = int(cells.max())
    glass = (cells > 0)
    dist = cv2.distanceTransform(glass.astype(np.uint8), cv2.DIST_L2, 3)
    core = glass & (dist > 2.0)
    sums = np.zeros((n + 1, 3))
    cnts = np.bincount(cells[core], minlength=n + 1).astype(np.float64)
    for c in range(3):
        sums[:, c] = np.bincount(cells[core], weights=lin[..., c][core], minlength=n + 1)
    thin_ids = np.where(cnts[1:] < 6)[0] + 1           # cells with no interior
    if len(thin_ids):
        m = np.isin(cells, thin_ids)
        c2 = np.bincount(cells[m], minlength=n + 1).astype(np.float64)
        s2 = np.zeros((n + 1, 3))
        for c in range(3):
            s2[:, c] = np.bincount(cells[m], weights=lin[..., c][m], minlength=n + 1)
        sel = np.zeros(n + 1, bool)
        sel[thin_ids] = True
        cnts = np.where(sel, c2, cnts)
        sums = np.where(sel[:, None], s2, sums)
    mean_lin = sums / np.maximum(cnts, 1.0)[:, None]   # (n+1, 3) linear

    # ---- calibrate to physical transmittance ----------------------------- #
    peak = np.percentile(mean_lin[1:].max(axis=1), 99.0)
    tau_cell = np.clip(mean_lin / max(peak, 1e-6) * TAU_MAX, TAU_FLOOR, 1.0)
    tau_cell[0] = 0.0

    # ---- within-cell mottle, mean-preserving ----------------------------- #
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    cell_lum = np.zeros(n + 1)
    cell_lum[:] = np.bincount(cells[core], weights=lum[core], minlength=n + 1) \
        / np.maximum(cnts, 1.0)
    cell_lum[0] = 1.0
    denom = np.maximum(cell_lum[cells], 1e-5)
    mottle = np.clip(lum / denom, *MOTTLE_CLIP)
    mottle = cv2.GaussianBlur(mottle.astype(np.float32), (0, 0), 1.2)
    mottle[~glass] = 1.0

    tau = tau_cell[cells] * mottle[..., None]
    tau = np.clip(tau, 0.0, 1.0)
    tau[~glass] = 0.0
    opacity = np.where(glass, 0.0, 1.0)
    opacity[~aperture] = 1.0                            # wall around the window

    # ---- write ----------------------------------------------------------- #
    out = os.path.join(out_root, design)
    os.makedirs(out, exist_ok=True)
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = (linear_to_srgb(tau) * 255.0 + 0.5).astype(np.uint8)
    rgba[..., 3] = ((1.0 - opacity) * 255.0 + 0.5).astype(np.uint8)   # A = openness
    cv2.imwrite(os.path.join(out, "glass_rgba.png"),
                cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA),
                [cv2.IMWRITE_PNG_COMPRESSION, 9])
    wh = int(round(web_width * H / W))
    web = cv2.resize(rgba, (web_width, wh), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out, "glass_rgba_web.png"),
                cv2.cvtColor(web, cv2.COLOR_RGBA2BGRA),
                [cv2.IMWRITE_PNG_COMPRESSION, 9])

    masked = art.copy()
    masked[~aperture] = 0
    cv2.imwrite(os.path.join(out, "window_art.png"), masked)

    qc = art.copy()
    qc[lead] = (0, 0, 255)
    edge = cv2.Canny(cv2.cvtColor(art, cv2.COLOR_BGR2GRAY), 100, 200) > 0
    qc[edge & ~lead] = (0, 255, 255)
    cv2.imwrite(os.path.join(out, "qc_alignment.png"),
                cv2.resize(qc, (W // 2, H // 2), interpolation=cv2.INTER_AREA))

    # ---- palette --------------------------------------------------------- #
    scale_m = meta["window_width_m"] / W
    cells_meta = {c["id"]: c for c in meta["cells"]}
    pal = []
    for i in range(1, n + 1):
        t = tau_cell[i]
        cm = cells_meta.get(i, {})
        cx, cy = cm.get("centroid_px", [0, 0])
        pal.append({
            "id": i,
            "semantic": cm.get("semantic", "sky"),
            "uv": [round(cx / W, 5), round((H - cy) / W, 5)],   # x in [0,1], y up
            "area_m2": round(cm.get("area_px", 0) * scale_m ** 2, 5),
            "tau_linear": [round(float(v), 5) for v in t],
            "optical_depth": [round(float(-math.log(max(v, 1e-4))), 4) for v in t],
            "srgb_hex": "#%02x%02x%02x" % tuple(
                (linear_to_srgb(t) * 255 + 0.5).astype(int)),
        })
    lum_t = tau_cell[1:] @ np.array([0.2126, 0.7152, 0.0722])
    summary = {
        "design": design, "candidate": candidate,
        "resolution": [W, H], "n_cells": n,
        "window_width_m": meta["window_width_m"], "aspect": meta["aspect"],
        "tau_max_calibration": TAU_MAX, "tau_floor": TAU_FLOOR,
        "glass_open_fraction_of_aperture": float(glass.sum() / aperture.sum()),
        "mean_transmittance": float(lum_t.mean()),
        "transmittance_percentiles": {str(p): float(np.percentile(lum_t, p))
                                      for p in (5, 25, 50, 75, 95)},
        "aperture_mean_transmittance": float(
            (tau.mean(-1) * (1 - opacity))[aperture].mean()),
        "cells": pal,
    }
    with open(os.path.join(out, "palette.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[{design}/{candidate}] cells={n} open={summary['glass_open_fraction_of_aperture']:.3f} "
          f"tau mean={summary['mean_transmittance']:.3f} "
          f"p5/50/95={lum_t.min():.3f}/{np.median(lum_t):.3f}/{np.percentile(lum_t,95):.3f} "
          f"aperture_tau={summary['aperture_mean_transmittance']:.3f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+",
                    default=["rose_celestial:jewel_s2024",
                             "tree_celestial:forest_s190"])
    args = ap.parse_args()
    out_root = os.path.join(ROOT, "outputs", "glass")
    chosen = []
    for pr in args.pairs:
        d, c = pr.split(":")
        chosen.append(build(d, c, out_root))
    with open(os.path.join(out_root, "chosen.json"), "w") as f:
        json.dump({"primary": chosen[0]["design"],
                   "designs": [{k: v for k, v in c.items() if k != "cells"}
                               for c in chosen]}, f, indent=1)


if __name__ == "__main__":
    main()
