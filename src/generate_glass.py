"""Living Light - Stage 1b: paint the window with SDXL + the team ControlNet.

The cartoon (stage 1a) already owns the lead lines and the identity of every
glass cell. Here SDXL Base 1.0, steered by our team-trained line/sketch
ControlNet, is asked to invent the *art*: palette, glass colour, painted
detail. The ControlNet guide is the cartoon's own line drawing, which is
exactly the white-on-black condition the ControlNet was trained on, so the
painted lead lines land on the lead lines we authored.

Several candidates are generated per design and scored on
  * control adherence  - edge F1 against its own guide minus F1 against a
    foreign guide, the metric the ControlNet was released with;
  * chroma             - how saturated and how varied the per-cell glass
    colours are;
  * projection utility - luminance spread and neighbour contrast, i.e. how
    much structure the window will throw onto the floor.
"""
import argparse
import itertools
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
CNET = os.environ.get("LIVINGLIGHT_CN_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "controlnet"))   # team ControlNet

NEG = ("blurry, out of focus, washed out, grey, desaturated, monochrome, flat, "
       "text, watermark, signature, frame, border, photograph of a building, "
       "people, faces, hands, low contrast, jpeg artifacts, noise")

TAIL = ("heavy black lead came between every piece of glass, backlit by brilliant "
        "light, luminous, richly saturated, intricate, masterpiece, sharp detail")

PROMPTS = {
    "tree_celestial": {
        "jewel": "a magnificent gothic cathedral stained glass window of a great tree "
                 "of life, dark bronze and burnt-umber glass trunk and branches rising "
                 "against a field of pale ivory and amber glass, emerald green leaves, "
                 "a deep cobalt blue rose window above, ruby and violet border, " + TAIL,
        "forest": "an enchanted forest stained glass window, a dark copper-brown tree "
                  "silhouetted against glowing jade and emerald green glass, honey "
                  "gold and amber sky, turquoise rose window, rose-pink blossoms, " + TAIL,
        "twilight": "a celestial stained glass window, a black and indigo tree "
                    "silhouette against deep sapphire night glass, a burning orange "
                    "and gold moon rose window above, silver white stars, " + TAIL,
    },
    "rose_celestial": {
        "jewel": "a magnificent gothic cathedral stained glass window, a golden sun "
                 "rose window of amber and ruby glass above a silver crescent moon, "
                 "deep cobalt blue night field, emerald and violet stars, " + TAIL,
        "forest": "an enchanted stained glass window, a jade and gold sun above a "
                  "pale aqua moon, field of emerald green and honey amber glass, "
                  "copper and rose accents, " + TAIL,
        "twilight": "a celestial stained glass window, a burning orange and gold sun "
                    "above a pale silver-white moon, deep sapphire and indigo field, "
                    "turquoise and violet stars, " + TAIL,
    },
    "botanical_lattice": {
        "jewel": "a magnificent gothic cathedral stained glass window, twin flowering "
                 "vines of emerald green glass on a field of ruby red and golden "
                 "amber, violet quatrefoil above, cobalt blue border, " + TAIL,
        "forest": "an art nouveau stained glass window, climbing jade green vines and "
                  "golden lilies on a honey amber field, copper stems, turquoise "
                  "quatrefoil, rose-pink blossoms, " + TAIL,
        "twilight": "a celestial stained glass window, silver-white vines and pale "
                    "aqua lilies against deep sapphire and indigo glass, burning gold "
                    "quatrefoil, violet border, " + TAIL,
    },
}


# --------------------------------------------------------------------------- #
def load_pipe():
    from diffusers import (ControlNetModel, StableDiffusionXLControlNetPipeline,
                           DPMSolverMultistepScheduler)
    cn = ControlNetModel.from_pretrained(CNET, variant="fp16", torch_dtype=torch.float16)
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        SDXL, controlnet=cn, variant="fp16", torch_dtype=torch.float16).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2,
        use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    return pipe


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def thin(mask):
    from skimage.morphology import skeletonize
    return skeletonize(mask > 0).astype(np.uint8)


def edge_f1(img_bgr, guide, tol=3):
    """F1 between Canny(output) and the thinned guide, within `tol` px."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(g, 100, 200) > 0
    t = thin(guide) > 0
    if e.sum() == 0 or t.sum() == 0:
        return 0.0
    k = 2 * tol + 1
    e_d = cv2.dilate(e.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    t_d = cv2.dilate(t.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    prec = (e & t_d).sum() / e.sum()
    rec = (t & e_d).sum() / t.sum()
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def cell_colors(img_bgr, cells, erode_px=2):
    """Mean interior colour of every glass cell (lead bleed eroded away)."""
    H, W = cells.shape
    if img_bgr.shape[:2] != (H, W):
        img_bgr = cv2.resize(img_bgr, (W, H), interpolation=cv2.INTER_CUBIC)
    glass = (cells > 0).astype(np.uint8)
    dist = cv2.distanceTransform(glass, cv2.DIST_L2, 3)
    core = (dist > erode_px) & (cells > 0)
    n = int(cells.max())
    lab = cells[core].astype(np.int64)
    img = img_bgr[core].astype(np.float64)
    cnt = np.bincount(lab, minlength=n + 1).astype(np.float64)
    out = np.zeros((n + 1, 3))
    for c in range(3):
        out[:, c] = np.bincount(lab, weights=img[:, c], minlength=n + 1)
    # cells too thin to have a core fall back to their full extent
    thin_ids = np.where(cnt[1:] < 6)[0] + 1
    if len(thin_ids):
        m = np.isin(cells, thin_ids)
        lab2 = cells[m].astype(np.int64)
        img2 = img_bgr[m].astype(np.float64)
        c2 = np.bincount(lab2, minlength=n + 1).astype(np.float64)
        s2 = np.zeros((n + 1, 3))
        for c in range(3):
            s2[:, c] = np.bincount(lab2, weights=img2[:, c], minlength=n + 1)
        sel = np.zeros(n + 1, bool)
        sel[thin_ids] = True
        cnt = np.where(sel, c2, cnt)
        out = np.where(sel[:, None], s2, out)
    cnt = np.maximum(cnt, 1.0)
    return (out / cnt[:, None])[1:]          # (n_cells, 3) BGR 0..255


def neighbour_pairs(cells, max_pairs=200000):
    """Adjacent cell-id pairs, found by looking *across* the lead lines.

    The offsets must be wider than a lead line (a bold came is ~16 px at the
    1536 px asset width) or the shifted sample lands back inside the same cell.
    """
    pairs = set()
    offs = []
    for r in (13, 22):
        offs += [(0, r), (r, 0), (int(r * 0.7), int(r * 0.7)), (int(r * 0.7), -int(r * 0.7))]
    for dy, dx in offs:
        a = cells[max(0, -dy):cells.shape[0] - max(0, dy),
                  max(0, -dx):cells.shape[1] - max(0, dx)]
        b = cells[max(0, dy):cells.shape[0] - max(0, -dy),
                  max(0, dx):cells.shape[1] - max(0, -dx)]
        m = (a > 0) & (b > 0) & (a != b)
        for u, v in zip(a[m][::5], b[m][::5]):
            pairs.add((min(u, v), max(u, v)))
            if len(pairs) >= max_pairs:
                return np.array(sorted(pairs))
    return np.array(sorted(pairs)) if pairs else np.zeros((0, 2), int)


def semantic_separation(cc, sem_of_cell):
    """Median Lab distance between cells of *different* authored regions, divided
    by the median distance between cells of the *same* region. >1 means the
    design's figures actually read as distinct glass."""
    lab = cv2.cvtColor(cc.astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(float)
    rng = np.random.RandomState(0)
    n = len(lab)
    if n < 8:
        return 1.0
    i = rng.randint(0, n, 20000)
    j = rng.randint(0, n, 20000)
    ok = i != j
    i, j = i[ok], j[ok]
    d = np.linalg.norm(lab[i] - lab[j], axis=1)
    same = sem_of_cell[i] == sem_of_cell[j]
    if same.sum() < 20 or (~same).sum() < 20:
        return 1.0
    return float(np.median(d[~same]) / max(np.median(d[same]), 1e-6))


def score_candidate(img_bgr, cells, guide, foreign_guide, pairs, sem_of_cell=None):
    f_own = edge_f1(img_bgr, guide)
    f_for = edge_f1(img_bgr, foreign_guide)
    cc = cell_colors(img_bgr, cells)
    hsv = cv2.cvtColor(cc.astype(np.uint8)[None], cv2.COLOR_BGR2HSV)[0].astype(float)
    sat = hsv[:, 1] / 255.0
    val = hsv[:, 2] / 255.0
    hue = hsv[:, 0] * 2.0
    hue_hist = np.histogram(hue, bins=12, range=(0, 360),
                            weights=sat)[0]
    hue_hist = hue_hist / max(hue_hist.sum(), 1e-6)
    hue_entropy = float(-(hue_hist * np.log(hue_hist + 1e-9)).sum() / np.log(12))
    lab = cv2.cvtColor(cc.astype(np.uint8)[None], cv2.COLOR_BGR2LAB)[0].astype(float)
    if len(pairs):
        d = np.linalg.norm(lab[pairs[:, 0] - 1] - lab[pairs[:, 1] - 1], axis=1)
        contrast = float(np.median(d))
    else:
        contrast = 0.0
    usable = float(((val > 0.12) & (val < 0.97)).mean())
    sep = semantic_separation(cc, sem_of_cell) if sem_of_cell is not None else 1.0
    return {
        "semantic_separation": sep,
        "edge_f1_own": float(f_own), "edge_f1_foreign": float(f_for),
        "control_score": float(f_own - f_for),
        "mean_saturation": float(sat.mean()), "mean_value": float(val.mean()),
        "hue_entropy": hue_entropy, "value_std": float(val.std()),
        "neighbour_contrast": contrast, "usable_value_frac": usable,
    }


def total(s):
    """Weighted candidate score: structure first, then colour, then projection."""
    return (2.2 * s["control_score"]
            + 1.0 * s["mean_saturation"]
            + 0.8 * s["hue_entropy"]
            + 1.2 * min(s["neighbour_contrast"] / 45.0, 1.0)
            + 0.8 * min(s["value_std"] / 0.28, 1.0)
            + 0.6 * s["usable_value_frac"]
            + 1.0 * min(max(s.get("semantic_separation", 1.0) - 1.0, 0.0) / 0.5, 1.0))


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+",
                    default=["tree_celestial", "rose_celestial", "botanical_lattice"])
    ap.add_argument("--prompts", nargs="+", default=["jewel", "forest", "twilight"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[190, 7, 2024])
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--cfg", type=float, default=5.4)
    ap.add_argument("--cscale", type=float, default=1.0)
    ap.add_argument("--cend", type=float, default=0.91)
    ap.add_argument("--score-only", action="store_true",
                    help="re-score cached candidates without loading SDXL")
    args = ap.parse_args()

    dd = os.path.join(ROOT, "outputs", "designs")
    guides = {n: cv2.imread(os.path.join(dd, n, "guide.png"), 0) for n in args.designs}
    cellsm = {n: np.load(os.path.join(dd, n, "cells.npy")) for n in args.designs}
    pairsm = {n: neighbour_pairs(cellsm[n]) for n in args.designs}
    semm = {}
    for n in args.designs:
        meta = json.load(open(os.path.join(dd, n, "cells.json")))["cells"]
        semm[n] = np.array([m["semantic"] for m in meta])
    foreign = {n: guides[[m for m in args.designs if m != n][0]] for n in args.designs} \
        if len(args.designs) > 1 else {n: np.zeros_like(guides[n]) for n in args.designs}

    pipe = None if args.score_only else load_pipe()
    rows = []
    for name in args.designs:
        gpil = Image.fromarray(cv2.cvtColor(guides[name], cv2.COLOR_GRAY2RGB))
        W, H = gpil.size
        outdir = os.path.join(dd, name, "candidates")
        os.makedirs(outdir, exist_ok=True)
        for pk, seed in itertools.product(args.prompts, args.seeds):
            tag = f"{pk}_s{seed}"
            path = os.path.join(outdir, tag + ".png")
            if args.score_only and not os.path.exists(path):
                continue
            if not os.path.exists(path):
                t0 = time.time()
                img = pipe(PROMPTS[name][pk], negative_prompt=NEG, image=gpil,
                           width=W, height=H, num_inference_steps=args.steps,
                           guidance_scale=args.cfg,
                           controlnet_conditioning_scale=args.cscale,
                           control_guidance_end=args.cend,
                           generator=torch.Generator("cuda").manual_seed(seed)).images[0]
                img.save(path)
                dt = time.time() - t0
            else:
                dt = float("nan")
            bgr = cv2.imread(path)
            s = score_candidate(bgr, cellsm[name], guides[name], foreign[name],
                                pairsm[name], semm[name])
            s.update(design=name, prompt=pk, seed=seed, file=path,
                     gen_seconds=round(dt, 2), total=round(total(s), 4))
            rows.append(s)
            print(f"{name:20s} {tag:14s} ctrl={s['control_score']:+.3f} "
                  f"sat={s['mean_saturation']:.2f} hue_H={s['hue_entropy']:.2f} "
                  f"nbr={s['neighbour_contrast']:5.1f} sep={s['semantic_separation']:.2f} "
                  f"TOTAL={s['total']:.3f} ({dt:.1f}s)")
    rows.sort(key=lambda r: -r["total"])
    with open(os.path.join(ROOT, "outputs", "candidate_scores.json"), "w") as f:
        json.dump({"peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "settings": vars(args), "rows": rows,
                   "note": ("control_score = edge_F1(output, own guide) - edge_F1(output, "
                            "a different design's guide). The three designs share lancet, "
                            "border and saddle-bar geometry, so the foreign baseline is "
                            "high and control_score understates adherence; edge_f1_own is "
                            "reported alongside.")}, f, indent=1)
    print("\n--- top 10 ---")
    for r in rows[:10]:
        print(f"  {r['total']:.3f}  {r['design']:18s}/{r['prompt']}_s{r['seed']:<5d}"
              f" f1_own={r['edge_f1_own']:.3f} ctrl={r['control_score']:+.3f}"
              f" sat={r['mean_saturation']:.2f} hueH={r['hue_entropy']:.2f}"
              f" nbr={r['neighbour_contrast']:.1f} sep={r['semantic_separation']:.2f}")
    print(f"peak GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
