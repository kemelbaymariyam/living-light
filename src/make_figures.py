"""Living Light - assemble the report figures from artefacts already on disk."""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REP = os.path.join(ROOT, "ideation", "reports_v1")
os.makedirs(REP, exist_ok=True)
F = cv2.FONT_HERSHEY_SIMPLEX


def lab(img, text, scale=0.5, y=22):
    cv2.putText(img, text, (8, y), F, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, y), F, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def rz(p, w, h, invert=False, gray=False):
    im = cv2.imread(p, 0 if gray else 1)
    if invert:
        im = 255 - im
    if gray or im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)


def fig_pipeline(design="rose_celestial", cand="jewel_s2024"):
    d = os.path.join(ROOT, "outputs", "designs", design)
    g = os.path.join(ROOT, "outputs", "glass", design)
    w, h = 300, 450
    panels = [
        (rz(os.path.join(d, "cartoon_lead.png"), w, h, invert=True, gray=True),
         "1. authored cartoon"),
        (rz(os.path.join(d, "guide.png"), w, h, gray=True),
         "2. ControlNet guide"),
        (rz(os.path.join(d, "candidates", cand + ".png"), w, h),
         "3. SDXL + team ControlNet"),
        (rz(os.path.join(g, "glass_rgba.png"), w, h),
         "4. calibrated transmittance"),
    ]
    out = np.hstack([lab(p.copy(), t, 0.45) for p, t in panels])
    cv2.imwrite(os.path.join(REP, "fig2_window_pipeline.png"), out)
    print("fig2_window_pipeline.png")


def fig_states(design="rose_celestial"):
    rd = os.path.join(ROOT, "outputs", "renders", design)
    names = ["t08p50", "t13p00", "t17p75", "t01p00"]
    labs = ["08:30  morning  (west wall)", "13:00  noon  (floor)",
            "17:45  evening  (east wall)", "01:00  full moon  (floor)"]
    rows = []
    for mode, tag in (("fixed", "FIXED EXPOSURE - physically comparable"),
                      ("cinematic", "CINEMATIC EXPOSURE - artistic, labelled")):
        tiles = []
        for n, l in zip(names, labs):
            im = rz(os.path.join(rd, f"{n}_{mode}.png"), 460, 259)
            tiles.append(lab(im, l, 0.42))
        strip = np.hstack(tiles)
        hdr = np.zeros((26, strip.shape[1], 3), np.uint8)
        lab(hdr, tag, 0.45, 18)
        rows += [hdr, strip]
    cv2.imwrite(os.path.join(REP, "fig3_four_states.png"), np.vstack(rows))
    print("fig3_four_states.png")


def fig_refined(design="rose_celestial"):
    base = os.path.join(ROOT, "outputs", "refined", design, "sweep_s0.22")
    names = ["t08p50", "t13p00", "t17p75", "t01p00"]
    labs = ["08:30", "13:00", "17:45", "01:00 moon"]
    rows = []
    for kind, tag in (("physical", "A - PHYSICAL ONLY (ray traced)"),
                      ("refined", "B - + SDXL/ControlNet refinement, strength 0.22")):
        tiles = [lab(rz(os.path.join(base, f"{n}_{kind}.png"), 460, 259), l, 0.42)
                 for n, l in zip(names, labs)]
        strip = np.hstack(tiles)
        hdr = np.zeros((26, strip.shape[1], 3), np.uint8)
        lab(hdr, tag, 0.45, 18)
        rows += [hdr, strip]
    cv2.imwrite(os.path.join(REP, "fig4_physical_vs_refined.png"), np.vstack(rows))
    print("fig4_physical_vs_refined.png")


def fig_crops(design="rose_celestial"):
    """Close crops of the light pool: physical / refined / learned."""
    base = os.path.join(ROOT, "outputs", "refined", design, "dataset")
    t = "t13p00"
    ph = cv2.imread(os.path.join(base, f"{t}_physical.png"))
    rf = cv2.imread(os.path.join(base, f"{t}_refined.png"))
    H, W = ph.shape[:2]
    box = (int(W * 0.17), int(H * 0.56), int(W * 0.52), int(H * 0.42))
    crop = lambda im: cv2.resize(im[box[1]:box[1] + box[3], box[0]:box[0] + box[2]],
                                 (600, 420), interpolation=cv2.INTER_CUBIC)
    tiles = [lab(crop(ph), "physical (ray traced)", 0.5),
             lab(crop(rf), "SDXL/ControlNet refined", 0.5)]
    cv2.imwrite(os.path.join(REP, "fig6_pool_detail.png"), np.hstack(tiles))
    print("fig6_pool_detail.png")


def fig_candidates():
    src = os.path.join(ROOT, "outputs", "designs")
    rows = []
    for d, cands in (("rose_celestial", ["jewel_s2024", "twilight_s2024", "forest_s2024"]),
                     ("tree_celestial", ["forest_s190", "twilight_s7", "jewel_s2024"]),
                     ("botanical_lattice", ["forest_s7", "jewel_s2024", "twilight_s190"])):
        tiles = []
        for c in cands:
            p = os.path.join(src, d, "candidates", c + ".png")
            tiles.append(lab(rz(p, 250, 375), f"{d[:4]}/{c}", 0.38, 18))
        rows.append(np.hstack(tiles))
    cv2.imwrite(os.path.join(REP, "fig1_candidates.png"), np.vstack(rows))
    print("fig1_candidates.png")


if __name__ == "__main__":
    fig_candidates()
    fig_pipeline()
    fig_states()
    fig_refined()
    fig_crops()
