"""Living Light - Gate 2 verification: is the light where physics says it is?

Three independent checks, run over a sweep of times. None of them look at the
rendered *picture*; they compare the renderer's direct-beam buffer against
closed-form predictions made from the sun/moon direction alone.

  A. POSITION. Trace the window's centre along the light direction until it
     meets a room surface. Compare that analytic point with the irradiance-
     weighted centroid of the renderer's beam buffer. If the projection
     did not move correctly with the light, this error would blow up.

  B. GATING. When a body is below the horizon, or on the far side of the
     window wall (cos < 0), the beam buffer must be exactly zero. A south
     window at the equinox never has the sun behind its wall while the sun is
     up, so this is additionally swept on the **June solstice**, when the sun
     rises in the north-east and sets in the north-west and really does spend
     hours above the horizon but behind the chapel's south wall.

     The sun is isolated for that sweep (the idealised full moon is the
     anti-sun, so at those very hours it is legitimately just above the
     horizon on the lit side).

  B2. CONTAINMENT. Every lit pixel is walked back along the light direction to
     the window plane. If the geometry is sound, essentially all of them must
     land inside the aperture. This is the test that cannot be faked by a
     projection drawn in the wrong place.

  C. PATTERN. A parallel beam projects the window onto a plane by an exact
     affine map. We build that map from the light direction, warp the glass
     transmittance texture through it, and correlate the result with the
     measured beam. High correlation means the projected pattern really is
     this window - its cells, its colours and its lead lines - and not a
     generic blob. The same correlation against a *different* design's
     texture is reported as a control.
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

import sunsky_v1 as sunsky
import render as R
from scene import Scene


_PN = {}


def aux_pn(sc, glass, cfg):
    """Camera-ray surface points/normals, computed once (the camera is fixed)."""
    if "pn" not in _PN:
        st = sunsky.state(13.0)
        _, _, aux, _ = R.render_time(glass, 13.0, "fixed", sc, cfg)
        _PN["pn"] = (aux["P"].reshape(-1, 3), aux["N"].reshape(-1, 3))
    return _PN["pn"]


def first_surface(origin, d, sc):
    """March from `origin` along `d` to the first room surface. Returns (pt, face)."""
    best_t, best_f = 1e9, -1
    planes = [(1, sc.y0, 0), (1, sc.y1, 1), (0, sc.x0, 2), (0, sc.x1, 3),
              (2, sc.z1, 5)]
    for comp, val, fid in planes:
        if abs(d[comp]) < 1e-9:
            continue
        t = (val - origin[comp]) / d[comp]
        if t <= 1e-6:
            continue
        p = origin + t * d
        ok = (sc.x0 - 1e-6 <= p[0] <= sc.x1 + 1e-6
              and sc.y0 - 1e-6 <= p[1] <= sc.y1 + 1e-6
              and sc.z0 - 1e-6 <= p[2] <= sc.z1 + 1e-6)
        if ok and t < best_t:
            best_t, best_f = t, fid
    return (origin + best_t * d, best_f) if best_f >= 0 else (None, -1)


FACE_NAME = {0: "floor", 1: "ceiling", 2: "west wall", 3: "east wall",
             4: "window wall", 5: "north wall"}


def containment(aux, beam, sc, glass, d):
    """Fraction of lit pixels that trace back into the window aperture."""
    P = aux["P"]
    w = beam.mean(-1)
    m = w > w.max() * 0.02
    if m.sum() < 200:
        return None
    s = (sc.z0 - P[..., 2]) / d[2]
    Q = P + s[..., None] * d
    u = (Q[..., 0] - sc.wx0) / (sc.wx1 - sc.wx0)
    v = (Q[..., 1] - sc.wy0) / (sc.wy1 - sc.wy0)
    inbox = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (s > 0)
    inap = glass.sample(u, v, "ap")[..., 0] > 0.5
    return (float((inbox & m).sum() / m.sum()),
            float((inap & m).sum() / m.sum()),
            float(u[m].min()), float(u[m].max()),
            float(v[m].min()), float(v[m].max()))


def affine_pattern(aux, beam, sc, glass, d, device):
    """Warp the glass texture along `d` onto the lit surface and correlate."""
    P = aux["P"]
    w = beam.mean(-1)
    m = w > w.max() * 0.02
    if m.sum() < 400:
        return None
    # for every lit pixel, walk back along d to the window plane
    s = (sc.z0 - P[..., 2]) / d[2]
    Q = P + s[..., None] * d
    u = (Q[..., 0] - sc.wx0) / (sc.wx1 - sc.wx0)
    v = (Q[..., 1] - sc.wy0) / (sc.wy1 - sc.wy0)
    pred = glass.sample(u, v, "tau")
    a = beam[m].mean(-1)
    b = pred[m].mean(-1)
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    return float((a * b).mean()), int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="rose_celestial")
    ap.add_argument("--control-design", default="tree_celestial")
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--times", nargs="+", type=float,
                    default=[3.0, 6.0, 7.5, 8.5, 10.0, 11.5, 13.0, 14.5, 16.0,
                             17.0, 17.75, 18.5, 19.5, 21.0, 23.0, 0.0, 1.0, 2.0])
    args = ap.parse_args()

    sc = Scene()
    sc.camera.width = args.width
    sc.camera.height = int(round(args.width * 9 / 16))
    glass = R.Glass(args.design)
    ctrl = R.Glass(args.control_design)
    dev = R.DEV
    cfg = dict(shadow_samples=12, area_samples=64)

    rows = []
    for t in args.times:
        st = sunsky.state(float(t))
        _, _, aux, meta = R.render_time(glass, t, "fixed", sc, cfg)
        beam = aux["E_beam"]
        P = aux["P"]
        w = beam.mean(-1)
        tot = float(w.sum())

        # which body, if any, should be lighting the room
        body, bdir, bE = None, None, 0.0
        for nm in ("sun", "moon"):
            if float(st[f"{nm}_E"]) > 0 and float(np.asarray(st[f"{nm}_dir"])[2]) < 0:
                e = float(st[f"{nm}_E"]) * float(st[f"{nm}_cos_window"])
                if e > bE:
                    body, bdir, bE = nm, -np.asarray(st[f"{nm}_dir"], float), e

        row = {"t": t, "body": body, "E_window": bE,
               "sun_alt": round(float(st["sun_alt"]), 2),
               "moon_alt": round(float(st["moon_alt"]), 2),
               "beam_total": tot}

        if body is None:
            row["gating_ok"] = bool(tot == 0.0)
            row["check"] = "GATED (no direct light may enter)"
        else:
            Wc = np.array([sc.win_cx, sc.win_sill + sc.win_h / 2, 0.0])
            pt, fid = first_surface(Wc, bdir, sc)
            row["predicted_surface"] = FACE_NAME.get(fid, "?")
            row["predicted_point"] = None if pt is None else [round(float(x), 3) for x in pt]
            if tot > 0:
                ww = w / w.sum()
                cen = (P * ww[..., None]).sum((0, 1))
                row["measured_centroid"] = [round(float(x), 3) for x in cen]
                if pt is not None:
                    row["centroid_error_m"] = round(
                        float(np.linalg.norm(cen.cpu().numpy() - pt)), 3)
                dT = torch.tensor(bdir, dtype=torch.float32, device=dev)
                ct = containment(aux, beam, sc, glass, dT)
                if ct:
                    row["backproject_in_window_frac"] = round(ct[0], 5)
                    row["backproject_in_aperture_frac"] = round(ct[1], 5)
                    row["backproject_uv_extent"] = [round(x, 3) for x in ct[2:]]
                c = affine_pattern(aux, beam, sc, glass, dT, dev)
                c2 = affine_pattern(aux, beam, sc, ctrl, dT, dev)
                if c:
                    row["pattern_corr_own"] = round(c[0], 4)
                    row["lit_pixels"] = c[1]
                if c2:
                    row["pattern_corr_control"] = round(c2[0], 4)
                row["check"] = "LIT"
            else:
                row["check"] = "lit, but the patch falls outside the camera view"
                row["in_view"] = False
        rows.append(row)

    print(f"{'t':>6} {'body':>5} {'E_win':>9} {'predicted':>12} "
          f"{'err(m)':>7} {'in_ap':>6} {'corr_own':>9} {'corr_ctrl':>9}")
    nfail = 0
    for r in rows:
        if r["body"] is None:
            ok = r.get("gating_ok")
            nfail += 0 if ok else 1
            print(f"{r['t']:6.2f} {'-':>5} {0.0:9.2e} {'(none)':>12} "
                  f"{'-':>7} {'-':>6} {'-':>9} {'-':>9}  "
                  f"beam={r['beam_total']:.3e} {'OK' if ok else 'LEAK!'}")
        else:
            iv = "" if r.get("in_view", True) else "   (patch outside camera view)"
            print(f"{r['t']:6.2f} {r['body']:>5} {r['E_window']:9.2e} "
                  f"{r['predicted_surface']:>12} {r.get('centroid_error_m', float('nan')):7.3f} "
                  f"{r.get('backproject_in_aperture_frac', float('nan')):6.3f} "
                  f"{r.get('pattern_corr_own', float('nan')):9.4f} "
                  f"{r.get('pattern_corr_control', float('nan')):9.4f}{iv}")
    # ---- B: gating sweep on the June solstice, when the sun really does go
    # behind the south wall while still being above the horizon ----
    solstice = dict(sunsky.SITE)
    solstice["date"] = (2026, 6, 21)
    gate_rows, leaks = [], 0
    print("\n-- gating sweep, June solstice (sun up but north of the wall) --")
    print(f"{'t':>6} {'sun_alt':>8} {'sun_az':>7} {'cosWin':>7} {'beam_total':>12}  verdict")
    for t in [4.5, 5.0, 5.5, 6.0, 6.5, 20.0, 20.5, 21.0, 21.5, 22.0]:
        st2 = sunsky.state(float(t), solstice)
        # isolate the sun: the idealised full moon is the anti-sun, so at these
        # hours it is legitimately just above the horizon on the lit side and
        # would otherwise be mistaken for a leak.
        st_sun = dict(st2)
        st_sun["moon_E"] = np.array(0.0)
        P_, N_ = aux_pn(sc, glass, cfg)
        _, beam2 = R.direct_irradiance(P_, N_, sc, glass, st_sun, cfg, split=True)
        tot2 = float(beam2.sum())
        cw = float(st2["sun_cos_window"])
        up = float(st2["sun_alt"]) > 0
        must_be_dark = up and cw <= 1e-6
        ok = (not must_be_dark) or tot2 == 0.0
        if must_be_dark and not ok:
            leaks += 1
        gate_rows.append({"t": t, "sun_alt": round(float(st2["sun_alt"]), 2),
                          "sun_az": round(float(st2["sun_az"]), 1),
                          "cos_window": round(cw, 4), "beam_total": tot2,
                          "sun_up_but_behind_wall": bool(must_be_dark),
                          "ok": bool(ok)})
        verdict = ("sun up BEHIND wall -> must be dark: "
                   + ("OK" if ok else "LEAK!")) if must_be_dark else \
            ("sun on the lit side" if up else "sun below the horizon")
        print(f"{t:6.2f} {float(st2['sun_alt']):8.2f} {float(st2['sun_az']):7.1f} "
              f"{cw:7.4f} {tot2:12.4e}  {verdict}")
    nfail += leaks

    lit = [r for r in rows if r["body"]]
    co = [r["pattern_corr_own"] for r in lit if "pattern_corr_own" in r]
    cc = [r["pattern_corr_control"] for r in lit if "pattern_corr_control" in r]
    er = [r["centroid_error_m"] for r in lit if "centroid_error_m" in r]
    summary = {
        "design": args.design, "control_design": args.control_design,
        "n_times": len(rows), "n_gated": sum(1 for r in rows if r["body"] is None),
        "gating_leaks": nfail,
        "solstice_gating_sweep": gate_rows,
        "n_sun_up_behind_wall": sum(1 for g in gate_rows if g["sun_up_but_behind_wall"]),
        "backproject_in_aperture_frac": None,
        "centroid_error_m": {"mean": float(np.mean(er)), "max": float(np.max(er))} if er else None,
        "pattern_corr_own": {"mean": float(np.mean(co)), "min": float(np.min(co))} if co else None,
        "pattern_corr_control": {"mean": float(np.mean(cc)), "max": float(np.max(cc))} if cc else None,
        "rows": rows,
    }
    bp = [r["backproject_in_aperture_frac"] for r in lit
          if "backproject_in_aperture_frac" in r]
    if bp:
        summary["backproject_in_aperture_frac"] = {
            "mean": float(np.mean(bp)), "min": float(np.min(bp))}
    out = os.path.join(ROOT, "ideation", "reports_v1", "gate2_lighting_verification.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\ngating leaks: {leaks} / "
          f"{summary['n_sun_up_behind_wall']} times with the sun up behind the wall")
    if bp:
        print(f"back-projection into the aperture: mean {np.mean(bp)*100:.2f}%, "
              f"worst {np.min(bp)*100:.2f}%")
    if er:
        print(f"centroid error: mean {np.mean(er):.3f} m, max {np.max(er):.3f} m")
    if co:
        print(f"pattern correlation: own {np.mean(co):.3f} (min {np.min(co):.3f})  "
              f"vs control design {np.mean(cc):.3f} (max {np.max(cc):.3f})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
