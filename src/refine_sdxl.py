"""Living Light - Gate 4: SDXL + the team ControlNet as a *refiner*.

Method B of the controlled experiment. Each frame is produced by

    SDXL img2img, init = the physical render at this exact time
                  ControlNet = the ONE shared structural line guide
                  noise      = the SAME latent noise for every time
                  strength   = low

Everything that could drift between frames is deliberately removed: the guide
is time-invariant (the architecture and every lead line are pinned), the noise
is identical, the prompt differs only by a short phrase derived from the
physical lighting state, and the init image already carries the correct
illumination geometry. SDXL's remaining freedom is surface appearance.

This is the opposite of prompting each hour independently, which the brief
rightly calls out: that would re-imagine the room every frame.

Metrics written to ideation/reports_v1/gate4_refinement.json:
  structure_f1        edge agreement with the shared guide (physical vs refined)
  window_identity     correlation of the window's per-cell colours against the
                      physical render - does the glass stay the same glass?
  lighting_corr       correlation of the lit region against the analytically
                      predicted projection - does the refinement respect the
                      physics it was given?
  temporal_drift      frame-to-frame change of the *unlit* architecture, after
                      removing the global brightness change
"""
import argparse
import json
import math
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

import render as R
import sunsky_v1 as sunsky
from scene import Scene
from scene_guide import SceneGuide, light_phrase

SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
CNET = os.environ.get("LIVINGLIGHT_CN_DIR", os.path.join(ROOT, "controlnet"))   # the team ControlNet (release f198951)

BASE_PROMPT = (
    "interior photograph of a small gothic stone chapel, one tall stained glass "
    "lancet window in the far wall, pale limestone ashlar walls, polished stone "
    "flagstone floor, coloured light from the stained glass projected across the "
    "floor and walls, atmospheric, volumetric, architectural photography, "
    "highly detailed, sharp")
NEG = ("people, figures, furniture, altar, pews, candles, text, watermark, "
       "signature, cartoon, illustration, blurry, distorted architecture, "
       "extra windows, doors, duplicated window, fisheye, tilted horizon")


def load_pipe():
    from diffusers import (ControlNetModel,
                           StableDiffusionXLControlNetImg2ImgPipeline,
                           DPMSolverMultistepScheduler)
    cn = ControlNetModel.from_pretrained(CNET, variant="fp16",
                                         torch_dtype=torch.float16)
    pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
        SDXL, controlnet=cn, variant="fp16", torch_dtype=torch.float16).to("cuda")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2,
        use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    return pipe


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def edge_f1(bgr, lines, tol=3):
    from skimage.morphology import skeletonize
    e = cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 100, 200) > 0
    t = skeletonize(lines > 0)
    if e.sum() == 0 or t.sum() == 0:
        return 0.0
    k = 2 * tol + 1
    ed = cv2.dilate(e.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    td = cv2.dilate(t.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    p = (e & td).sum() / e.sum()
    r = (t & ed).sum() / t.sum()
    return 0.0 if p + r == 0 else float(2 * p * r / (p + r))


def corr(a, b, m):
    a = a[m].astype(np.float64)
    b = b[m].astype(np.float64)
    if a.size < 50 or a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()))


def window_identity(ref_bgr, out_bgr, winmask):
    """Do the glass cells keep their colours? Correlate hue+chroma in-window."""
    if winmask.sum() < 200:
        return float("nan")
    a = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    b = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    cs = []
    for ch in (1, 2):                      # a*, b* - colour, not brightness
        cs.append(corr(a[..., ch], b[..., ch], winmask))
    return float(np.nanmean(cs))


def lighting_corr(out_bgr, aux, sc, glass, st):
    """Does the refined image still carry the predicted projected pattern?"""
    beam = aux["E_beam"]
    w = beam.mean(-1)
    if float(w.max()) <= 0:
        return float("nan"), 0
    m = (w > w.max() * 0.05)
    if int(m.sum()) < 500:
        return float("nan"), 0
    body = "sun" if float(st["sun_E"]) * float(st["sun_cos_window"]) > \
        float(st["moon_E"]) * float(st["moon_cos_window"]) else "moon"
    d = -np.asarray(st[f"{body}_dir"], np.float32)
    dT = torch.tensor(d, device=beam.device)
    P = aux["P"]
    s = (sc.z0 - P[..., 2]) / dT[2]
    Q = P + s[..., None] * dT
    u = (Q[..., 0] - sc.wx0) / (sc.wx1 - sc.wx0)
    v = (Q[..., 1] - sc.wy0) / (sc.wy1 - sc.wy0)
    pred = glass.sample(u, v, "tau").mean(-1).cpu().numpy()
    lum = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    mm = m.cpu().numpy()
    return corr(lum, pred.astype(np.float64), mm), int(mm.sum())


def detail_gain(ref_bgr, out_bgr, m):
    """High-frequency energy added by the refinement (>1 = more detail)."""
    f = lambda x: cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(
        np.float64), cv2.CV_64F)
    a, b = f(ref_bgr)[m], f(out_bgr)[m]
    return float(b.std() / max(a.std(), 1e-9))


def delta_arch(ref_bgr, out_bgr, m):
    """How much the refinement actually changed the architecture (0-255)."""
    a = ref_bgr.astype(np.float64)[m]
    b = out_bgr.astype(np.float64)[m]
    return float(np.abs(b - a).mean())


def temporal_drift(prev, cur, archmask):
    """Mean |difference| on static architecture after removing global gain."""
    if prev is None:
        return float("nan")
    a = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY).astype(np.float64)
    am, bm = a[archmask], b[archmask]
    if am.size < 100 or am.mean() < 1e-6:
        return float("nan")
    g = bm.mean() / max(am.mean(), 1e-6)
    return float(np.abs(bm - am * g).mean())


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="rose_celestial")
    ap.add_argument("--times", nargs="+", type=float, default=None)
    ap.add_argument("--sweep-step", type=float, default=None,
                    help="hours; generate a uniform sweep instead of --times")
    ap.add_argument("--strength", type=float, default=0.32)
    ap.add_argument("--cscale", type=float, default=0.85)
    ap.add_argument("--steps", type=int, default=26)
    ap.add_argument("--cfg", type=float, default=5.4)
    ap.add_argument("--cend", type=float, default=0.91)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--width", type=int, default=1152)
    ap.add_argument("--mode", default="cinematic")
    ap.add_argument("--tag", default="gate4")
    args = ap.parse_args()

    times = args.times if args.times is not None else (
        list(np.arange(0.0, 24.0, args.sweep_step)) if args.sweep_step
        else [8.5, 13.0, 17.75, 1.0])

    sc = Scene()
    sc.camera.width = args.width
    sc.camera.height = int(round(args.width * 9 / 16 / 8) * 8)
    glass = R.Glass(args.design)
    sg = SceneGuide(glass, sc, args.design)
    S = sg.static()
    guide_pil = Image.fromarray(S["guide"])
    face = S["face"]
    winmask = face == 4
    arch = (face != 0) & (face != 4)         # walls + ceiling: must not change

    outdir = os.path.join(ROOT, "outputs", "refined", args.design, args.tag)
    os.makedirs(outdir, exist_ok=True)
    cv2.imwrite(os.path.join(outdir, "_guide.png"),
                cv2.cvtColor(S["guide"], cv2.COLOR_RGB2BGR))

    pipe = load_pipe()
    rows = []
    prev_phys = prev_ref = None
    for t in times:
        d = sg.dynamic(t, args.mode)
        phys = d["rgb"]
        init = Image.fromarray(cv2.cvtColor(phys, cv2.COLOR_BGR2RGB))
        prompt = BASE_PROMPT + ", " + light_phrase(d["state"])
        t0 = time.time()
        out = pipe(prompt=prompt, negative_prompt=NEG,
                   image=init, control_image=guide_pil,
                   strength=args.strength, num_inference_steps=args.steps,
                   guidance_scale=args.cfg,
                   controlnet_conditioning_scale=args.cscale,
                   control_guidance_end=args.cend,
                   generator=torch.Generator("cuda").manual_seed(args.seed)
                   ).images[0]
        dt = time.time() - t0
        ref = cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
        name = f"t{t:05.2f}".replace(".", "p")
        cv2.imwrite(os.path.join(outdir, name + "_physical.png"), phys)
        cv2.imwrite(os.path.join(outdir, name + "_refined.png"), ref)

        lc_p, npx = lighting_corr(phys, d["aux"], sc, glass, d["state"])
        lc_r, _ = lighting_corr(ref, d["aux"], sc, glass, d["state"])
        row = {
            "t": float(t), "prompt_suffix": light_phrase(d["state"]),
            "seconds": round(dt, 2),
            "structure_f1_physical": round(edge_f1(phys, S["lines"]), 4),
            "structure_f1_refined": round(edge_f1(ref, S["lines"]), 4),
            "window_identity": round(window_identity(phys, ref, winmask), 4),
            "lighting_corr_physical": None if np.isnan(lc_p) else round(lc_p, 4),
            "lighting_corr_refined": None if np.isnan(lc_r) else round(lc_r, 4),
            "lit_pixels": npx,
            "detail_gain": round(detail_gain(phys, ref, arch), 4),
            "delta_arch": round(delta_arch(phys, ref, arch), 3),
            "drift_physical": temporal_drift(prev_phys, phys, arch),
            "drift_refined": temporal_drift(prev_ref, ref, arch),
            "cinematic_ev": round(d["ev"], 3),
        }
        rows.append(row)
        prev_phys, prev_ref = phys, ref
        print(f"t={t:5.2f} f1 {row['structure_f1_physical']:.3f}->"
              f"{row['structure_f1_refined']:.3f}  winID {row['window_identity']:.3f}  "
              f"lightcorr {str(row['lighting_corr_physical']):>6}->"
              f"{str(row['lighting_corr_refined']):>6}  "
              f"drift {row['drift_physical']:.2f}/{row['drift_refined']:.2f}  ({dt:.1f}s)")

    def mn(k):
        v = [r[k] for r in rows if r[k] is not None and not
             (isinstance(r[k], float) and math.isnan(r[k]))]
        return float(np.mean(v)) if v else None

    summary = {
        "design": args.design, "tag": args.tag,
        "settings": {k: v for k, v in vars(args).items()},
        "base_prompt": BASE_PROMPT, "negative_prompt": NEG,
        "shared_guide": True, "shared_noise_seed": args.seed,
        "resolution": [sc.camera.width, sc.camera.height],
        "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "means": {k: mn(k) for k in
                  ("structure_f1_physical", "structure_f1_refined",
                   "window_identity", "lighting_corr_physical",
                   "lighting_corr_refined", "detail_gain", "delta_arch",
                   "drift_physical", "drift_refined", "seconds")},
        "rows": rows,
    }
    os.makedirs(os.path.join(ROOT, "ideation", "reports_v1"), exist_ok=True)
    rp = os.path.join(ROOT, "ideation", "reports_v1", f"{args.tag}_refinement_{args.design}.json")
    with open(rp, "w") as f:
        json.dump(summary, f, indent=1)
    print("\nmeans:")
    for k, v in summary["means"].items():
        print(f"  {k:26s} {v if v is None else round(v, 4)}")
    print(f"peak GPU {summary['peak_gpu_gib']} GiB  -> {rp}")


if __name__ == "__main__":
    main()
