"""Living Light v2 - emit the viewer's constants from the Python model.

Same contract as v1: every number the WebGL shader uses is generated from
scene2.py / sunsky.py / the glass asset, never typed into the page.

The shader cannot run a 1000-patch radiosity solve, so as in v1 it uses the
average-interreflection formula with a constant fitted here against the
offline renderer - but now multiplied by the shader's own SDF ambient
occlusion, which is what carries the relief geometry.
"""
import json
import math
import os
import shutil
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC); sys.path.insert(0, HERE)

import sunsky
import render2 as R2
from scene2 import Scene2


def main():
    sc = Scene2()
    sc.camera.width, sc.camera.height = 640, 360
    chosen = json.load(open(os.path.join(ROOT, "outputs", "v2", "glass", "chosen.json")))
    out = {"version": 2, "scene": sc.as_dict(), "site": sunsky.SITE,
           "exposure_fixed": R2.EXPOSURE_FIXED,
           "cinematic_gamma": sunsky.CINEMATIC_GAMMA,
           "e_noon_reference": sunsky.E_NOON_REFERENCE,
           "lux_ref": sunsky.LUX_REF, "tau_rgb": sunsky.TAU_RGB.tolist(),
           "twilight_alt": sunsky.TWILIGHT_ALT.tolist(),
           "twilight_lux": sunsky.TWILIGHT_LUX.tolist(),
           "starlight_lux": sunsky.STARLIGHT_LUX,
           "full_moon_normal_lux": sunsky.FULL_MOON_NORMAL_LUX,
           "solar_constant": sunsky.SOLAR_CONSTANT,
           "luminous_efficacy": sunsky.LUMINOUS_EFFICACY,
           "area_total": sc.surface_area(),
           "tex_gain": json.load(open(os.path.join(ROOT, "assets", "chapel", "tex_gain.json"))),
           # only the chapel settings that an exported window actually uses
           "variants": {v: o for v, o in __import__("scene2").VARIANTS.items()
                        if v in {__import__("scene2").DESIGN_VARIANT.get(d["design"], "a") for d in chosen["designs"]}},
           "variant_gains": {v: json.load(open(os.path.join(ROOT, "assets", "chapel", v, "tex_gain.json")))
                             for v in __import__("scene2").VARIANTS
                             if v in {__import__("scene2").DESIGN_VARIANT.get(d["design"], "a") for d in chosen["designs"]}
                             and os.path.exists(os.path.join(ROOT, "assets", "chapel", v, "tex_gain.json"))},
           "dates": [{"key": "fullmoon", "label": "Feb 1, 2026 - full moon", "date": [2026, 2, 1],
                      "note": "KAIST, Daejeon (36.4 N). Low winter sun all day (37 deg at noon): golden rays at "
                              "sunrise and sunset, wide rays through the nave at midday. The full moon (exact at "
                              "07:09 on Feb 2) shines through the glass from about 22:00 to 03:00."},
                     {"key": "equinox", "label": "March equinox", "date": [2026, 3, 20],
                      "note": "KAIST, Daejeon (36.4 N): the noon sun stands at about 53.6 deg - the light pool stays "
                              "close to the window wall."},
                     {"key": "winter", "label": "December solstice", "date": [2026, 12, 21],
                      "note": "Noon sun at about 30.2 deg due south: the low winter light reaches deep into the "
                              "chapel."},
                     {"key": "summer", "label": "June solstice", "date": [2026, 6, 21],
                      "note": "Noon sun at about 77 deg, almost overhead; the midnight full moon is low (~30 deg) "
                              "and throws the window's pattern at night."}],
           "designs": []}

    times = list(np.arange(0.0, 24.0, 1.0))
    for d in chosen["designs"]:
        name = d["design"]
        g = R2.Glass2(name)
        tau = g.tau.reshape(-1, 3)
        apm = g.ap.reshape(-1) > 0.5
        mean_tau = tau[apm].mean(0).cpu().numpy()
        A_win = 0.78 * sc.win_w * sc.win_h
        num = den = 0.0
        ratios = []
        import dataclasses
        # calibrate the window's ambient on window light only: every flame off
        sc_nc = dataclasses.replace(sc, candles=False, sconces=False, votives=False, lamp=False)
        for t in times:
            st = sunsky.state(float(t))
            _, passes, gb = R2.render(g, st, sc_nc, dict(shadow_samples=8, area_n=8))
            alb = gb["albedo"].clamp_min(1e-4)
            ind_E = (passes["indirect"] * math.pi / alb)
            off = float(ind_E.mean())
            e = float(sunsky.window_incidence(st))
            ana = e * A_win * float(mean_tau.mean()) * (0.6 / 0.4) / sc.surface_area()
            ao_mean = float(gb["AO"].mean())
            ana = ana * ao_mean
            if off > 0 and ana > 0:
                num += off * ana
                den += ana * ana
                ratios.append(off / ana)
        k = num / den
        rel = np.array(ratios) / k
        out["designs"].append({
            "name": name, "candidate": d["candidate"],
            "variant": __import__("scene2").DESIGN_VARIANT.get(name, "a"),
            "texture": f"glass_{name}.png", "surface": f"surf_{name}.png",
            "mean_tau_rgb": [round(float(x), 5) for x in mean_tau],
            "ambient_calibration": round(float(k), 5),
            "glow_cells": [[round(float(v), 5) for v in (*p_, a_, *c_)] for p_, a_, c_ in
                           zip(*[x.cpu().numpy() for x in R2.glow_cells(g, sc)])],
            "ambient_fit": {"n_times": len(ratios),
                            "rel_err_mean_abs_pct": round(float(np.mean(np.abs(rel - 1)) * 100), 2),
                            "rel_err_max_pct": round(float(np.max(np.abs(rel - 1)) * 100), 2)},
        })
        print(f"[{name}] ambient k={k:.4f}  mean |err| "
              f"{np.mean(np.abs(rel-1))*100:.1f}%  max {np.max(np.abs(rel-1))*100:.1f}%")

    vdir = os.path.join(ROOT, "viewer2")
    os.makedirs(vdir, exist_ok=True)
    with open(os.path.join(vdir, "scene_data.js"), "w") as f:
        f.write("// GENERATED by src/v2/export2.py - do not edit by hand.\n"
                "window.LL = " + json.dumps(out, indent=1) + ";\n")
    ref = []
    for t in np.arange(0, 24, 0.25):
        st = sunsky.state(float(t))
        ref.append({"t": round(float(t), 4),
                    "sun_alt": float(f"{float(st['sun_alt']):.9g}"),
                    "moon_alt": float(f"{float(st['moon_alt']):.9g}"),
                    "sun_E": float(f"{float(st['sun_E']):.9g}"),
                    "sky_E": float(f"{float(st['sky_E']):.9g}")})
    with open(os.path.join(vdir, "sunsky_reference.js"), "w") as f:
        f.write("window.LL_SUNREF = " + json.dumps(ref) + ";\n")
    for dd in out["designs"]:
        gd = os.path.join(ROOT, "outputs", "v2", "glass", dd["name"])
        shutil.copy(os.path.join(gd, "glass_rgba_web.png"),
                    os.path.join(vdir, dd["texture"]))
        shutil.copy(os.path.join(gd, "glass_surface_web.png"),
                    os.path.join(vdir, dd["surface"]))
    # viewer2/sunsky.js is kept by hand (JS mirror of sunsky.py, incl. the 2-degree horizon fade); not copied from v1
    # each chapel setting's own SDXL paintings (the wall strip is cut to 8192 px for WebGL)
    import cv2
    for v in __import__("scene2").VARIANTS:
        src = os.path.join(ROOT, "assets", "chapel", v)
        if not os.path.isdir(src):
            continue
        os.makedirs(os.path.join(vdir, v), exist_ok=True)
        for f in os.listdir(src):
            if not f.endswith(".jpg"):
                continue
            im = cv2.imread(os.path.join(src, f))
            if im.shape[1] > 8192:
                im = cv2.resize(im, (8192, int(round(im.shape[0] * 8192 / im.shape[1]))), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(vdir, v, f), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("-> viewer2/scene_data.js, sunsky_reference.js, textures")


if __name__ == "__main__":
    main()
