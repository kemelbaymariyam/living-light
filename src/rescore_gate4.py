"""Living Light - fairer scoring of the Gate 4 strength sweep.

The first pass measured the projected pattern with a Pearson correlation on raw
luminance. That conflates two very different failures: SDXL *destroying* the
projected pattern, and SDXL merely re-grading its tone. Spearman rank
correlation is invariant to any monotone tone change, so the gap between the
two tells us which one actually happened.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import render as R
import sunsky_v1 as sunsky
from scene import Scene
from scene_guide import SceneGuide


def predicted_pattern(aux, sc, glass, st):
    beam = aux["E_beam"]
    w = beam.mean(-1)
    if float(w.max()) <= 0:
        return None, None
    m = (w > w.max() * 0.05).cpu().numpy()
    if m.sum() < 500:
        return None, None
    body = "sun" if float(st["sun_E"]) * float(st["sun_cos_window"]) > \
        float(st["moon_E"]) * float(st["moon_cos_window"]) else "moon"
    d = torch.tensor(-np.asarray(st[f"{body}_dir"], np.float32), device=beam.device)
    P = aux["P"]
    s = (sc.z0 - P[..., 2]) / d[2]
    Q = P + s[..., None] * d
    u = (Q[..., 0] - sc.wx0) / (sc.wx1 - sc.wx0)
    v = (Q[..., 1] - sc.wy0) / (sc.wy1 - sc.wy0)
    return glass.sample(u, v, "tau").mean(-1).cpu().numpy(), m


def main():
    design = "rose_celestial"
    sc = Scene()
    sc.camera.width = 1152
    sc.camera.height = int(round(1152 * 9 / 16 / 8) * 8)
    glass = R.Glass(design)
    sg = SceneGuide(glass, sc, design)
    times = [8.5, 13.0, 17.75, 1.0]
    cache = {}
    for t in times:
        d = sg.dynamic(t, "cinematic")
        pred, m = predicted_pattern(d["aux"], sc, glass, d["state"])
        cache[t] = (pred, m)

    tags = sorted(glob.glob(os.path.join(ROOT, "outputs", "refined", design, "sweep_s*")))
    out = []
    print(f"{'strength':>9}{'pearson_phys':>14}{'pearson_ref':>13}"
          f"{'spearman_phys':>15}{'spearman_ref':>14}{'rank_retained':>15}")
    base = None
    for tag in tags:
        s = float(os.path.basename(tag).replace("sweep_s", ""))
        pp, pr, sp, sr = [], [], [], []
        for t in times:
            pred, m = cache[t]
            if pred is None:
                continue
            nm = f"t{t:05.2f}".replace(".", "p")
            ph = cv2.imread(os.path.join(tag, nm + "_physical.png"))
            rf = cv2.imread(os.path.join(tag, nm + "_refined.png"))
            lp = cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY).astype(np.float64)[m]
            lr = cv2.cvtColor(rf, cv2.COLOR_BGR2GRAY).astype(np.float64)[m]
            pv = pred[m].astype(np.float64)
            idx = np.linspace(0, len(pv) - 1, min(len(pv), 20000)).astype(int)
            pp.append(np.corrcoef(lp, pv)[0, 1])
            pr.append(np.corrcoef(lr, pv)[0, 1])
            sp.append(spearmanr(lp[idx], pv[idx]).statistic)
            sr.append(spearmanr(lr[idx], pv[idx]).statistic)
        row = {"strength": s, "pearson_physical": float(np.mean(pp)),
               "pearson_refined": float(np.mean(pr)),
               "spearman_physical": float(np.mean(sp)),
               "spearman_refined": float(np.mean(sr))}
        row["rank_retained"] = row["spearman_refined"] / row["spearman_physical"]
        out.append(row)
        print(f"{s:9.2f}{row['pearson_physical']:14.4f}{row['pearson_refined']:13.4f}"
              f"{row['spearman_physical']:15.4f}{row['spearman_refined']:14.4f}"
              f"{row['rank_retained']*100:14.1f}%")
    rp = os.path.join(ROOT, "ideation", "reports_v1", "gate4_strength_sweep.json")
    with open(rp, "w") as f:
        json.dump({"design": design, "times": times,
                   "note": ("Spearman is invariant to monotone tone changes, so "
                            "rank_retained isolates whether the projected pattern "
                            "itself survived the refinement."),
                   "rows": out}, f, indent=1)
    print(f"-> {rp}")


if __name__ == "__main__":
    main()
