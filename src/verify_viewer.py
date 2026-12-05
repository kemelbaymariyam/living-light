"""Living Light - how faithful is the browser preview?

The WebGL viewer re-implements render.py's light transport but replaces the
4-bounce patch radiosity with a fitted average-interreflection term. render.py
can run that same approximation (`ambient="analytic"`), so we can measure the
difference with the very same code that produces the reference frames, rather
than by eyeballing two pictures.

Reported per time: PSNR and max channel error of the tone-mapped 8-bit image,
plus the error restricted to the directly lit patch (which the viewer computes
*exactly*, so it should be essentially zero there).
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import render as R
import sunsky_v1 as sunsky
from scene import Scene


def main():
    sc = Scene()
    sc.camera.width, sc.camera.height = 960, 540
    design = sys.argv[1] if len(sys.argv) > 1 else "rose_celestial"
    vd = open(os.path.join(ROOT, "ideation", "viewer_v1", "scene_data.js")).read()
    vd = json.loads(vd[vd.index("{"):vd.rstrip().rstrip(";").rindex("}") + 1])
    k = {d["name"]: d["ambient_calibration"] for d in vd["designs"]}[design]
    g = R.Glass(design)
    ref_cfg = dict(shadow_samples=16, area_samples=100, ambient="radiosity")
    vw_cfg = dict(shadow_samples=16, area_samples=100, ambient="analytic",
                  ambient_k=k)
    rows = []
    times = list(np.arange(0.0, 24.0, 1.0))
    print(f"ambient calibration k = {k}")
    print(f"{'t':>6}{'mode':>11}{'PSNR dB':>9}{'max err':>9}{'lit PSNR':>10}")
    for t in times:
        for mode in ("fixed", "cinematic"):
            a, lin_a, aux, _ = R.render_time(g, t, mode, sc, ref_cfg)
            b, lin_b, _, _ = R.render_time(g, t, mode, sc, vw_cfg)
            A = (a.clamp(0, 1) * 255).round()
            B = (b.clamp(0, 1) * 255).round()
            mse = float(((A - B) ** 2).mean())
            psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-9))
            mx = float((A - B).abs().max())
            lit = aux["E_beam"].mean(-1)
            m = lit > lit.max() * 0.05 if float(lit.max()) > 0 else None
            if m is not None and int(m.sum()) > 100:
                lm = float((((A - B) ** 2).mean(-1))[m].mean())
                lp = 10 * np.log10(255.0 ** 2 / max(lm, 1e-9))
            else:
                lp = float("nan")
            rows.append({"t": float(t), "exposure_mode": mode,
                         "psnr_db": round(float(psnr), 2), "max_abs_err": mx,
                         "lit_patch_psnr_db": None if np.isnan(lp) else round(float(lp), 2)})
            print(f"{t:6.1f}{mode:>11}{psnr:9.2f}{mx:9.0f}"
                  f"{lp if not np.isnan(lp) else float('nan'):10.2f}")
    ps = [r["psnr_db"] for r in rows]
    lps = [r["lit_patch_psnr_db"] for r in rows if r["lit_patch_psnr_db"]]
    summary = {"design": design, "ambient_calibration": k,
               "n_comparisons": len(rows),
               "psnr_db": {"mean": float(np.mean(ps)), "min": float(np.min(ps))},
               "lit_patch_psnr_db": {"mean": float(np.mean(lps)),
                                     "min": float(np.min(lps))} if lps else None,
               "max_abs_err_8bit": max(r["max_abs_err"] for r in rows),
               "note": ("The viewer computes the direct beam, the glass "
                        "transmittance and the window area light exactly as the "
                        "offline renderer does; the only approximation is the "
                        "uniform interreflection fill."),
               "rows": rows}
    out = os.path.join(ROOT, "ideation", "reports_v1", "viewer_fidelity.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\nwhole frame : mean {np.mean(ps):.2f} dB, worst {np.min(ps):.2f} dB")
    if lps:
        print(f"lit patch   : mean {np.mean(lps):.2f} dB, worst {np.min(lps):.2f} dB")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
