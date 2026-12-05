"""Living Light v2 - a physical stained-glass material.

The v1 asset read transmittance straight off the SDXL painting's luminance.
That conflated two different things and made the window far too dark: a
generated backlit painting carries tone mapping, painted shading and specular
highlights, none of which are optical density. The whole window passed only
14.8 % of the light falling on it, so the room could never be bright.

v2 separates the two quantities a real glazier would separate:

  CHROMATICITY  *which* wavelengths a cell passes. Taken from the painting -
                this is genuinely what SDXL decided, and it is preserved
                exactly. c = rgb / max(rgb).

  DENSITY       *how much* passes. NOT taken from the painting's luminance.
                Derived from the cell's colour saturation, which is the
                physical proxy for colourant loading in pot-metal glass:
                a deeply saturated cell is heavily loaded and therefore
                denser; a pale cell is near water-white.

                    T_peak = T_pale - (T_pale - T_deep) * s^gamma

                with T_pale = 0.88 (near water-white) and T_deep = 0.42
                (heavy pot-metal). Published luminous transmittances for
                antique cathedral glass sit in roughly the 0.1-0.8 band, which
                is what this produces, where v1 produced 0.02-0.52.

  tau = c * T_peak * (1 - R)^2            two air/glass interfaces, R = 0.043

The same split is what lets the glass stay *the same glass* under sun and
moon: tau never changes, only the light falling on it.

Three more physical effects v1 lacked:

  * SURFACE. A Fresnel term with n = 1.52 and a gently wavy normal map, so the
    glass reads as a polished surface rather than a painted card.
  * THICKNESS. Hand-blown glass varies in thickness. The painting's
    *high-frequency* variation is kept as a real thickness/mottle term;
    its *low-frequency* variation is discarded, because that is the painter's
    shading, not the glass.
  * SCATTER. Antique glass is slightly diffusing; a per-cell scatter weight
    feeds the renderer's soft window glow.

Outputs in outputs/v2/glass/<design>/ - the v1 asset is never touched.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

from glass_asset import srgb_to_linear, linear_to_srgb   # noqa: E402

T_PALE = 0.88          # near water-white antique glass
T_DEEP = 0.42          # heavily loaded pot-metal
SAT_GAMMA = 1.15
N_GLASS = 1.52
R0 = ((N_GLASS - 1) / (N_GLASS + 1)) ** 2       # 0.0426 at normal incidence
SURFACE_LOSS = (1 - R0) ** 2                    # two interfaces
MOTTLE_CLIP = (0.72, 1.38)
SHADING_SIGMA_FRAC = 0.33      # blur radius as a fraction of cell size
WAVE_AMPL = 0.055              # normal-map slope amplitude


def build(design, candidate, out_root):
    dd = os.path.join(ROOT, "outputs", "designs", design)
    gd = os.path.join(ROOT, "outputs", "glass", design)
    cells = np.load(os.path.join(dd, "cells.npy"))
    aperture = cv2.imread(os.path.join(dd, "aperture.png"), 0) > 127
    meta = json.load(open(os.path.join(dd, "cells.json")))
    v1 = json.load(open(os.path.join(gd, "palette.json")))
    H, W = cells.shape

    art = cv2.imread(os.path.join(dd, "candidates", candidate + ".png"))
    art = cv2.resize(art, (W, H), interpolation=cv2.INTER_CUBIC)
    lin = srgb_to_linear(cv2.cvtColor(art, cv2.COLOR_BGR2RGB))

    n = int(cells.max())
    glass = cells > 0
    dist = cv2.distanceTransform(glass.astype(np.uint8), cv2.DIST_L2, 3)
    core = glass & (dist > 2.0)

    def cell_mean(field, mask):
        s = np.zeros((n + 1, field.shape[-1]) if field.ndim == 3 else (n + 1,))
        c = np.bincount(cells[mask], minlength=n + 1).astype(np.float64)
        if field.ndim == 3:
            for k in range(field.shape[-1]):
                s[:, k] = np.bincount(cells[mask], weights=field[..., k][mask],
                                      minlength=n + 1)
            return s / np.maximum(c, 1)[:, None], c
        s[:] = np.bincount(cells[mask], weights=field[mask], minlength=n + 1)
        return s / np.maximum(c, 1), c

    mean_lin, cnt = cell_mean(lin, core)
    thin = np.where(cnt[1:] < 6)[0] + 1
    if len(thin):
        m2 = np.isin(cells, thin)
        alt, c2 = cell_mean(lin, m2)
        sel = np.zeros(n + 1, bool)
        sel[thin] = True
        mean_lin = np.where(sel[:, None], alt, mean_lin)

    # ---- chromaticity (from SDXL) and density (from saturation) ---------- #
    peak = np.maximum(mean_lin.max(axis=1, keepdims=True), 1e-6)
    chroma = np.clip(mean_lin / peak, 0.0, 1.0)
    sat = 1.0 - chroma.min(axis=1)
    t_peak = T_PALE - (T_PALE - T_DEEP) * np.power(np.clip(sat, 0, 1), SAT_GAMMA)
    tau_cell = np.clip(chroma * t_peak[:, None] * SURFACE_LOSS, 0.0, 1.0)
    tau_cell[0] = 0.0
    scatter_cell = np.clip(0.22 + 0.45 * sat, 0.0, 0.85)   # denser glass diffuses more
    scatter_cell[0] = 0.0

    # ---- separate painted shading from physical thickness variation ------ #
    lum = lin @ np.array([0.2126, 0.7152, 0.0722])
    cl, _ = cell_mean(lum, core)
    cl[0] = 1.0
    rel = lum / np.maximum(cl[cells], 1e-5)
    px_per_cell = math.sqrt(np.median([c["area_px"] for c in meta["cells"]]))
    sigma = max(1.5, SHADING_SIGMA_FRAC * px_per_cell)
    shading = cv2.GaussianBlur(rel.astype(np.float32), (0, 0), sigma)
    mottle = np.clip(rel / np.maximum(shading, 1e-3), *MOTTLE_CLIP)  # hi-freq only
    mottle = cv2.GaussianBlur(mottle.astype(np.float32), (0, 0), 0.9)
    mottle[~glass] = 1.0
    shading[~glass] = 1.0

    tau = np.clip(tau_cell[cells] * mottle[..., None], 0.0, 1.0)
    tau[~glass] = 0.0
    open_mask = glass.astype(np.float32)

    # ---- gently wavy surface normals for the Fresnel highlight ----------- #
    rng = np.random.RandomState(5)
    small = rng.randn(max(8, H // 36), max(8, W // 36)).astype(np.float32)
    wave = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    wave = cv2.GaussianBlur(wave, (0, 0), 7.0)
    wave /= max(wave.std(), 1e-6)
    gx = cv2.Sobel(wave, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(wave, cv2.CV_32F, 0, 1, ksize=5)
    sc = WAVE_AMPL / max(np.abs(np.stack([gx, gy])).std(), 1e-6)
    nx, ny = gx * sc, gy * sc
    nz = np.sqrt(np.maximum(1.0 - nx ** 2 - ny ** 2, 1e-4))
    normal = np.stack([nx, ny, nz], -1)
    normal[~glass] = (0, 0, 1)

    # ---- write ----------------------------------------------------------- #
    out = os.path.join(out_root, design)
    os.makedirs(out, exist_ok=True)
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = (linear_to_srgb(tau) * 255 + 0.5).astype(np.uint8)
    rgba[..., 3] = (open_mask * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(out, "glass_rgba.png"),
                cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    # surface map: RG = normal xy, B = per-pixel scatter, A = aperture
    surf = np.zeros((H, W, 4), np.uint8)
    surf[..., 0] = ((normal[..., 0] * 0.5 / WAVE_AMPL + 0.5).clip(0, 1) * 255).astype(np.uint8)
    surf[..., 1] = ((normal[..., 1] * 0.5 / WAVE_AMPL + 0.5).clip(0, 1) * 255).astype(np.uint8)
    surf[..., 2] = (scatter_cell[cells] * 255).astype(np.uint8)
    surf[..., 3] = (aperture * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out, "glass_surface.png"),
                cv2.cvtColor(surf, cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    for wdt in (1024,):
        hh = int(round(wdt * H / W))
        cv2.imwrite(os.path.join(out, f"glass_rgba_web.png"),
                    cv2.cvtColor(cv2.resize(rgba, (wdt, hh), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 9])
        cv2.imwrite(os.path.join(out, f"glass_surface_web.png"),
                    cv2.cvtColor(cv2.resize(surf, (wdt, hh), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_RGBA2BGRA), [cv2.IMWRITE_PNG_COMPRESSION, 9])

    lum_t = tau_cell[1:] @ np.array([0.2126, 0.7152, 0.0722])
    v1lum = np.array([c["tau_linear"] for c in v1["cells"]]) @ np.array([0.2126, 0.7152, 0.0722])
    ap_tau = float((tau.mean(-1) * open_mask)[aperture].mean())
    summary = {
        "version": 2, "design": design, "candidate": candidate,
        "model": {"T_pale": T_PALE, "T_deep": T_DEEP, "sat_gamma": SAT_GAMMA,
                  "n_glass": N_GLASS, "R0": R0, "surface_loss": SURFACE_LOSS,
                  "mottle_clip": MOTTLE_CLIP, "shading_sigma_px": sigma,
                  "wave_amplitude": WAVE_AMPL},
        "n_cells": n, "resolution": [W, H],
        "luminous_tau": {"mean": float(lum_t.mean()),
                         **{f"p{p}": float(np.percentile(lum_t, p)) for p in (5, 50, 95)}},
        "v1_luminous_tau": {"mean": float(v1lum.mean()),
                            **{f"p{p}": float(np.percentile(v1lum, p)) for p in (5, 50, 95)}},
        "gain_vs_v1": float(lum_t.mean() / v1lum.mean()),
        "aperture_mean_transmittance": ap_tau,
        "v1_aperture_mean_transmittance": v1["aperture_mean_transmittance"],
        "mean_scatter": float(scatter_cell[1:].mean()),
        "cells": [{"id": i, "semantic": v1["cells"][i - 1]["semantic"],
                   "chromaticity": [round(float(x), 4) for x in chroma[i]],
                   "saturation": round(float(sat[i]), 4),
                   "t_peak": round(float(t_peak[i]), 4),
                   "tau_linear": [round(float(x), 5) for x in tau_cell[i]],
                   "scatter": round(float(scatter_cell[i]), 4),
                   "srgb_hex": "#%02x%02x%02x" % tuple(
                       (linear_to_srgb(tau_cell[i]) * 255 + 0.5).astype(int))}
                  for i in range(1, n + 1)],
    }
    with open(os.path.join(out, "palette.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[{design}] v2 luminous tau mean {lum_t.mean():.3f} "
          f"(p5 {np.percentile(lum_t,5):.3f} p50 {np.percentile(lum_t,50):.3f} "
          f"p95 {np.percentile(lum_t,95):.3f})")
    print(f"   v1 was mean {v1lum.mean():.3f} -> gain x{lum_t.mean()/v1lum.mean():.2f}")
    print(f"   whole window now passes {ap_tau*100:.1f}% (v1: "
          f"{v1['aperture_mean_transmittance']*100:.1f}%)")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+",
                    default=["rose_celestial:jewel_s2024", "tree_celestial:forest_s190"])
    a = ap.parse_args()
    outr = os.path.join(ROOT, "outputs", "v2", "glass")
    chosen = []
    for pr in a.pairs:
        d, c = pr.split(":")
        chosen.append(build(d, c, outr))
    with open(os.path.join(outr, "chosen.json"), "w") as f:
        json.dump({"primary": chosen[0]["design"],
                   "designs": [{k: v for k, v in c.items() if k != "cells"}
                               for c in chosen]}, f, indent=1)
