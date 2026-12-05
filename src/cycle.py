"""Living Light - render the full day/night cycle.

Produces, from one pass of the physical renderer:
  * outputs/video/<design>_day_cycle_<mode>.mp4 - the 24 h cycle with a burnt-in
    read-out of the lighting state, in both the fixed and the cinematic
    exposure so the two can be compared honestly;
  * ideation/viewer_v1/frames/... + ideation/viewer_v1/frames_data.js - a coarse set of baked frames the
    browser viewer falls back to when WebGL2 is unavailable.

The linear radiance is computed once per time step and tone-mapped twice, so
the two exposure modes are guaranteed to come from the identical physics.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import render as R
import sunsky_v1 as sunsky
from scene import Scene

FONT = cv2.FONT_HERSHEY_SIMPLEX


def phase_of(st):
    a = float(st["sun_alt"])
    az = float(st["sun_az"])
    if a > 30:
        return "MIDDAY"
    if a > 10:
        return "MORNING" if az < 180 else "AFTERNOON"
    if a > 0:
        return "SUNRISE" if az < 180 else "SUNSET"
    if a > -6:
        return "DAWN" if az < 180 else "DUSK"
    if a > -18:
        return "TWILIGHT"
    return "MOONLIT NIGHT" if float(st["moon_alt"]) > 0 else "DEEP NIGHT"


def fmt_lux(e):
    v = e * sunsky.LUX_REF
    if v >= 1000:
        return f"{v/1000:.0f} klx" if v >= 10000 else f"{v/1000:.1f} klx"
    if v >= 1:
        return f"{v:.1f} lx"
    if v >= 1e-3:
        return f"{v:.3f} lx"
    return f"{v:.1e} lx"


def hud(img, st, t, mode, ev, design):
    h, w = img.shape[:2]
    s = w / 1280.0
    ov = img.copy()
    cv2.rectangle(ov, (0, h - int(84 * s)), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)

    hh = int(t) % 24
    mm = int(round((t - int(t)) * 60)) % 60
    txt = lambda p, s_, sc, col, th=1: cv2.putText(
        img, s_, p, FONT, sc * s, col, th, cv2.LINE_AA)

    txt((int(26 * s), h - int(44 * s)), f"{hh:02d}:{mm:02d}", 1.25, (255, 255, 255), 2)
    txt((int(150 * s), h - int(46 * s)), phase_of(st), 0.52, (120, 200, 250), 1)
    dom = str(st["dominant"]).upper()
    col = {"SUN": (110, 200, 250), "MOON": (235, 205, 160), "SKY": (190, 190, 190)}[dom]
    txt((int(150 * s), h - int(26 * s)), f"dominant source: {dom}", 0.46, col, 1)

    rx = int(w - 470 * s)
    txt((rx, h - int(56 * s)),
        f"sun  {float(st['sun_alt']):+6.1f} alt  {float(st['sun_az']):5.1f} az   "
        f"{fmt_lux(float(st['sun_E'])):>9}", 0.42, (200, 200, 200))
    txt((rx, h - int(38 * s)),
        f"moon {float(st['moon_alt']):+6.1f} alt  {float(st['moon_az']):5.1f} az   "
        f"{fmt_lux(float(st['moon_E'])):>9}", 0.42, (200, 200, 200))
    inc = (float(st["sun_E"]) * float(st["sun_cos_window"])
           + float(st["moon_E"]) * float(st["moon_cos_window"])
           + 0.5 * float(st["sky_E"]))
    e_lbl = "fixed exposure (physically comparable)" if mode == "fixed" \
        else f"cinematic exposure  +{ev:.1f} EV  [artistic]"
    txt((rx, h - int(20 * s)), f"on the glass {fmt_lux(inc):>9}   {e_lbl}",
        0.42, (150, 190, 150) if mode == "fixed" else (150, 170, 230))

    # timeline
    y = h - int(72 * s)
    x0, x1 = int(26 * s), w - int(26 * s)
    cv2.line(img, (x0, y), (x1, y), (70, 70, 70), max(1, int(2 * s)))
    px = int(x0 + (x1 - x0) * (t / 24.0))
    cv2.line(img, (px, y - int(6 * s)), (px, y + int(6 * s)), (255, 255, 255),
             max(1, int(2 * s)))
    txt((int(26 * s), int(30 * s)), "LIVING LIGHT", 0.55, (230, 225, 215), 1)
    txt((int(26 * s), int(50 * s)),
        f"{design.replace('_',' ')}  |  {sunsky.SITE['name']}  |  "
        f"{'-'.join(str(x) for x in sunsky.SITE['date'])}  |  south-facing window",
        0.40, (150, 148, 142), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="rose_celestial")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=24.0)
    ap.add_argument("--bake-step-min", type=int, default=30)
    ap.add_argument("--bake-width", type=int, default=640)
    ap.add_argument("--no-bake", action="store_true")
    args = ap.parse_args()

    sc = Scene()
    sc.camera.width = args.width
    sc.camera.height = int(round(args.width * 9 / 16))
    glass = R.Glass(args.design)
    cfg = dict(shadow_samples=20, area_samples=121)

    nframes = int(round(args.fps * args.seconds))
    vdir = os.path.join(ROOT, "outputs", "video")
    os.makedirs(vdir, exist_ok=True)
    writers = {}
    for mode in ("cinematic", "fixed"):
        p = os.path.join(vdir, f"{args.design}_day_cycle_{mode}.mp4")
        w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                            (sc.camera.width, sc.camera.height))
        assert w.isOpened(), p
        writers[mode] = (w, p)

    bake_times = []
    if not args.no_bake:
        bake_times = [i * args.bake_step_min / 60.0
                      for i in range(int(24 * 60 / args.bake_step_min))]
    bdir = os.path.join(ROOT, "ideation", "viewer_v1", "frames", args.design)
    os.makedirs(bdir, exist_ok=True)
    baked = []
    next_bake = 0

    import time as _t
    t0 = _t.time()
    for i in range(nframes):
        t = 24.0 * i / nframes
        st = sunsky.state(t)
        lin, aux = R.render(glass, st, sc, cfg)
        ev = float(sunsky.cinematic_ev(st))
        for mode in ("cinematic", "fixed"):
            e = R.EXPOSURE_FIXED * (2.0 ** (ev if mode == "cinematic" else 0.0))
            img = R.to_png(R.tonemap(lin, e))
            writers[mode][0].write(hud(img.copy(), st, t, mode, ev, args.design))
        # baked fallback frames
        while next_bake < len(bake_times) and bake_times[next_bake] <= t + 1e-9:
            bt = bake_times[next_bake]
            bst = sunsky.state(bt)
            blin, _ = R.render(glass, bst, sc, cfg)
            bev = float(sunsky.cinematic_ev(bst))
            for mode in ("cinematic", "fixed"):
                e = R.EXPOSURE_FIXED * (2.0 ** (bev if mode == "cinematic" else 0.0))
                bimg = R.to_png(R.tonemap(blin, e))
                bw = args.bake_width
                bimg = cv2.resize(bimg, (bw, int(round(bw * 9 / 16))),
                                  interpolation=cv2.INTER_AREA)
                fn = f"{mode}_{int(round(bt*60)):04d}.jpg"
                cv2.imwrite(os.path.join(bdir, fn), bimg,
                            [cv2.IMWRITE_JPEG_QUALITY, 72])
                baked.append({"design": args.design, "exposure": mode,
                              "t": round(bt, 4),
                              "file": f"frames/{args.design}/{fn}"})
            next_bake += 1
        if i % 60 == 0:
            print(f"  frame {i:4d}/{nframes}  t={t:5.2f}  "
                  f"{str(st['dominant']):>4}  ({_t.time()-t0:.0f}s)")
    for mode, (w, p) in writers.items():
        w.release()
        print(f"video -> {p}  ({os.path.getsize(p)/1e6:.1f} MB)")

    if baked:
        idx = {"design_default": args.design,
               "step_minutes": args.bake_step_min,
               "width": args.bake_width, "frames": baked}
        with open(os.path.join(ROOT, "ideation", "viewer_v1", "frames_data.js"), "w") as f:
            f.write("// GENERATED by src/cycle.py\nwindow.LL_FRAMES = "
                    + json.dumps(idx) + ";\n")
        tot = sum(os.path.getsize(os.path.join(ROOT, "ideation", "viewer_v1", b["file"]))
                  for b in baked)
        print(f"baked {len(baked)} fallback frames, {tot/1e6:.2f} MB total")
    print(f"total {_t.time()-t0:.0f}s, peak GPU "
          f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
