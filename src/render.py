"""Living Light - Stage 2b: the physically grounded renderer.

A small ray tracer written directly in torch, because the one thing this
project cannot compromise on is *coloured transmission*: light has to pick up
the colour of the individual glass cell it passed through, and lead lines have
to block it. A conventional opaque shadow map cannot express that, so we trace
the shadow ray back to the window and multiply by the glass transmittance at
the exact point where the ray crosses the glass.

What is computed, per camera pixel:

  1. The first surface hit inside the room box (6 faces). If the ray lands in
     the window aperture, we are looking at backlit glass instead.
  2. **Direct sun / moon.** For each of K jittered directions inside the solar
     (or lunar) disc, cross the ray back through the inner face of the wall at
     z = 0 and through the outer face at z = -wall_thickness. The beam only
     survives if *both* crossings are inside the aperture - that is the stone
     reveal doing its work - and it is then multiplied by the glass
     transmittance tau(u, v) at the inner crossing. The spread of the K
     directions is the solar disc convolved with the glass's own scatter, so
     the pattern softens with distance from the window but stays readable.
  3. **The window as an area light.** The sky, plus the fraction of the direct
     beam that antique glass scatters, re-emits from the glass as a diffuse
     source. We integrate over M stratified points on the aperture with the
     proper cos/r^2 form factor, so the glow falls off correctly and is tinted
     by whichever cells are nearest.
  4. **One bounce of interior light.** The room is a convex empty box, so every
     patch sees every other patch and the form factor needs no visibility
     test. Direct irradiance is evaluated on a coarse patch grid, turned into
     radiosity, and gathered at quarter resolution. This is what keeps the
     night interior from being a black frame, and it bleeds the colour of the
     light pool onto the surrounding stone.
  5. A weak glossy term on the flagstones, which reflects the window.

Exposure is fixed by default so that times of day are directly comparable.
`--exposure cinematic` applies the clearly labelled artistic curve from
sunsky.cinematic_ev and reports the number of stops in the metadata.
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

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import sunsky_v1 as sunsky
from scene import SCENE, Scene

EXPOSURE_FIXED = 38.0        # one constant for every time of day
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# glass texture
# --------------------------------------------------------------------------- #
class Glass:
    """tau (RGB transmittance incl. lead blocking) and the aperture mask."""

    def __init__(self, design, device=DEV, max_width=1536):
        gdir = os.path.join(ROOT, "outputs", "glass", design)
        rgba = cv2.imread(os.path.join(gdir, "glass_rgba.png"), cv2.IMREAD_UNCHANGED)
        rgba = cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA)
        ap = cv2.imread(os.path.join(ROOT, "outputs", "designs", design,
                                     "aperture.png"), 0)
        if rgba.shape[1] > max_width:
            h = int(round(max_width * rgba.shape[0] / rgba.shape[1]))
            rgba = cv2.resize(rgba, (max_width, h), interpolation=cv2.INTER_AREA)
            ap = cv2.resize(ap, (max_width, h), interpolation=cv2.INTER_AREA)
        from glass_asset import srgb_to_linear
        tau = srgb_to_linear(rgba[..., :3])
        open_ = (rgba[..., 3:4].astype(np.float64) / 255.0)
        t = tau * open_                                 # lead blocks the light
        self.tau = torch.tensor(t, dtype=torch.float32, device=device)
        self.ap = torch.tensor(ap.astype(np.float32) / 255.0, device=device)
        self.H, self.W = self.tau.shape[:2]
        self.palette = json.load(open(os.path.join(gdir, "palette.json")))
        self.design = design

    def sample(self, u, v, what="tau"):
        """Bilinear sample. u in [0,1] left->right, v in [0,1] sill->apex."""
        src = self.tau if what == "tau" else self.ap[..., None]
        x = u * (self.W - 1)
        y = (1.0 - v) * (self.H - 1)
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        x = x.clamp(0, self.W - 1)
        y = y.clamp(0, self.H - 1)
        x0 = x.floor().long()
        y0 = y.floor().long()
        x1 = (x0 + 1).clamp(max=self.W - 1)
        y1 = (y0 + 1).clamp(max=self.H - 1)
        fx = (x - x0.float())[..., None]
        fy = (y - y0.float())[..., None]
        v00 = src[y0, x0]
        v10 = src[y0, x1]
        v01 = src[y1, x0]
        v11 = src[y1, x1]
        out = (v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy)
               + v01 * (1 - fx) * fy + v11 * fx * fy)
        return out * inside[..., None]


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
FACE_NORMALS = torch.tensor([[0, 1, 0], [0, -1, 0], [1, 0, 0],
                             [-1, 0, 0], [0, 0, 1], [0, 0, -1]], dtype=torch.float32)


def box_exit(o, d, sc):
    """Nearest exit of the room box for rays starting inside. Returns t, face."""
    eps = 1e-7
    big = torch.full_like(d[..., 0], 1e9)
    ts, faces = [], []
    for axis, (lo, hi, fl, fh) in enumerate(
            [(sc.y0, sc.y1, 0, 1), (sc.x0, sc.x1, 2, 3), (sc.z0, sc.z1, 4, 5)]):
        comp = {0: 1, 1: 0, 2: 2}[axis]
        dc = d[..., comp]
        oc = o[..., comp] if o.dim() > 1 else o[comp]
        tlo = torch.where(dc < -eps, (lo - oc) / dc, big)
        thi = torch.where(dc > eps, (hi - oc) / dc, big)
        ts.append(torch.minimum(tlo, thi))
        faces.append(torch.where(tlo < thi, torch.full_like(tlo, fl),
                                 torch.full_like(tlo, fh)))
    T = torch.stack(ts, -1)
    F = torch.stack(faces, -1)
    t, idx = T.min(-1)
    face = torch.gather(F, -1, idx[..., None])[..., 0].long()
    return t, face


def window_uv(P, sc):
    u = (P[..., 0] - sc.wx0) / (sc.wx1 - sc.wx0)
    v = (P[..., 1] - sc.wy0) / (sc.wy1 - sc.wy0)
    return u, v


def beam_transmittance(P, d, sc, glass, n_samples, cone_rad, generator=None):
    """Transmittance of the window along direction `d` from points `P`.

    `d` points *towards* the light. Both the inner (z=0) and the outer
    (z=-wall_thickness) faces of the reveal must be cleared.
    """
    dz = d[..., 2] if d.dim() > 1 else d[2]
    # the light must come from the -z (south, outside) side
    shape = P.shape[:-1]
    acc = torch.zeros((*shape, 3), device=P.device)
    if float(torch.as_tensor(dz).max()) >= -1e-4 and d.dim() == 1:
        return acc
    base = d / torch.linalg.norm(d)
    # orthonormal tangent frame around the mean direction
    tmp = torch.tensor([0.0, 1.0, 0.0], device=P.device)
    if abs(float(base[1])) > 0.9:
        tmp = torch.tensor([1.0, 0.0, 0.0], device=P.device)
    t1 = torch.cross(base, tmp, dim=-1)
    t1 = t1 / torch.linalg.norm(t1)
    t2 = torch.cross(base, t1, dim=-1)
    g = generator
    for k in range(n_samples):
        if n_samples == 1:
            dd = base
        else:
            # concentric-ish stratified disc sample
            r = math.sqrt((k + 0.5) / n_samples) * cone_rad
            a = 2.399963 * k                      # golden angle
            dd = base + t1 * (r * math.cos(a)) + t2 * (r * math.sin(a))
            dd = dd / torch.linalg.norm(dd)
        s_in = (sc.z0 - P[..., 2]) / dd[2]
        Qin = P + s_in[..., None] * dd
        s_out = (sc.z0 - sc.wall_thickness - P[..., 2]) / dd[2]
        Qout = P + s_out[..., None] * dd
        u_i, v_i = window_uv(Qin, sc)
        u_o, v_o = window_uv(Qout, sc)
        tau = glass.sample(u_i, v_i, "tau")
        ap_o = glass.sample(u_o, v_o, "ap")
        acc = acc + tau * ap_o * (s_in > 0)[..., None]
    return acc / n_samples


def window_area_light(P, N, sc, glass, radiance, n_samples=64, seed=0):
    """Irradiance at P from the window treated as a diffuse emitter.

    `radiance` is (3,) exterior illuminance on the window plane; the emitted
    radiance at a point of the glass is radiance * tau / pi.
    """
    shape = P.shape[:-1]
    out = torch.zeros((*shape, 3), device=P.device)
    if float(radiance.max()) <= 0:
        return out
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = int(math.sqrt(n_samples))
    area = (sc.wx1 - sc.wx0) * (sc.wy1 - sc.wy0)
    jit = torch.rand((n * n, 2), generator=g).to(P.device)
    idx = torch.arange(n * n, device=P.device)
    us = ((idx % n).float() + jit[:, 0]) / n
    vs = ((idx // n).float() + jit[:, 1]) / n
    taus = glass.sample(us, vs, "tau")                 # (n*n, 3)
    qx = sc.wx0 + us * (sc.wx1 - sc.wx0)
    qy = sc.wy0 + vs * (sc.wy1 - sc.wy0)
    dA = area / (n * n)
    chunk = 16
    for i in range(0, n * n, chunk):
        Q = torch.stack([qx[i:i + chunk], qy[i:i + chunk],
                         torch.zeros_like(qx[i:i + chunk])], -1)       # (c,3)
        W = Q.view(*([1] * len(shape)), -1, 3) - P[..., None, :]       # (...,c,3)
        r2 = (W * W).sum(-1).clamp_min(1e-6)
        r = r2.sqrt()
        wdir = W / r[..., None]
        cos_p = (wdir * N[..., None, :]).sum(-1).clamp_min(0.0)
        cos_q = (-wdir[..., 2]).clamp_min(0.0)         # window normal (0,0,1) inward
        ff = (cos_p * cos_q / r2) * dA / math.pi
        out = out + (ff[..., None] * taus[i:i + chunk]).sum(-2)
    return out * radiance


# --------------------------------------------------------------------------- #
# patches for the one-bounce gather
# --------------------------------------------------------------------------- #
def build_patches(sc, n=18, device=DEV):
    P, N, A, alb = [], [], [], []
    ax, ay, az = sc.x1 - sc.x0, sc.y1 - sc.y0, sc.z1 - sc.z0

    def grid(a, b, m):
        return (torch.arange(m, device=device).float() + 0.5) / m * (b - a) + a

    faces = [
        ("floor", (0, 1, 0), sc.albedo_floor,
         lambda i, j: (grid(sc.x0, sc.x1, n)[i], torch.full_like(i.float(), sc.y0),
                       grid(sc.z0, sc.z1, n)[j]), ax * az),
        ("ceiling", (0, -1, 0), sc.albedo_ceiling,
         lambda i, j: (grid(sc.x0, sc.x1, n)[i], torch.full_like(i.float(), sc.y1),
                       grid(sc.z0, sc.z1, n)[j]), ax * az),
        ("west", (1, 0, 0), sc.albedo_wall,
         lambda i, j: (torch.full_like(i.float(), sc.x0), grid(sc.y0, sc.y1, n)[i],
                       grid(sc.z0, sc.z1, n)[j]), ay * az),
        ("east", (-1, 0, 0), sc.albedo_wall,
         lambda i, j: (torch.full_like(i.float(), sc.x1), grid(sc.y0, sc.y1, n)[i],
                       grid(sc.z0, sc.z1, n)[j]), ay * az),
        ("south", (0, 0, 1), sc.albedo_wall,
         lambda i, j: (grid(sc.x0, sc.x1, n)[i], grid(sc.y0, sc.y1, n)[j],
                       torch.full_like(i.float(), sc.z0)), ax * ay),
        ("north", (0, 0, -1), sc.albedo_wall,
         lambda i, j: (grid(sc.x0, sc.x1, n)[i], grid(sc.y0, sc.y1, n)[j],
                       torch.full_like(i.float(), sc.z1)), ax * ay),
    ]
    ii, jj = torch.meshgrid(torch.arange(n, device=device),
                            torch.arange(n, device=device), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    for name, nrm, a, fn, area in faces:
        x, y, z = fn(ii, jj)
        pts = torch.stack([x, y, z], -1)
        al = torch.tensor(a, dtype=torch.float32, device=device).expand(n * n, 3).clone()
        if name == "south":          # the window is a light source, not a reflector
            inw = ((pts[:, 0] > sc.wx0) & (pts[:, 0] < sc.wx1)
                   & (pts[:, 1] > sc.wy0) & (pts[:, 1] < sc.wy1))
            al[inw] = 0.0
        P.append(pts)
        N.append(torch.tensor(nrm, dtype=torch.float32,
                              device=device).expand(n * n, 3))
        A.append(torch.full((n * n,), area / (n * n), device=device))
        alb.append(al)
    return (torch.cat(P), torch.cat(N), torch.cat(A), torch.cat(alb))


_PATCH_CACHE = {}


def patch_system(sc, n, device=DEV):
    """Patches plus their patch-to-patch form factors.

    The room never moves, so the form-factor matrix is time-invariant and is
    built once and reused for every frame. The room is a convex empty box, so
    every patch sees every other patch and no visibility test is needed.
    """
    key = (n, sc.x0, sc.x1, sc.y0, sc.y1, sc.z0, sc.z1, sc.wx0, sc.wx1,
           sc.wy0, sc.wy1, str(device))
    if key in _PATCH_CACHE:
        return _PATCH_CACHE[key]
    P, N, A, alb = build_patches(sc, n, device)
    m = P.shape[0]
    FF = torch.zeros((m, m), device=device)
    step = 512
    for i in range(0, m, step):
        W = P[None, :, :] - P[i:i + step, None, :]
        r2 = (W * W).sum(-1).clamp_min(1e-6)
        r = r2.sqrt()
        wd = W / r[..., None]
        ci = (wd * N[i:i + step, None, :]).sum(-1).clamp_min(0)
        cj = (-wd * N[None, :, :]).sum(-1).clamp_min(0)
        FF[i:i + step] = ci * cj / r2 * A[None, :] / math.pi
    FF.fill_diagonal_(0.0)
    _PATCH_CACHE[key] = (P, N, A, alb, FF)
    return _PATCH_CACHE[key]


def radiosity(E_direct, alb, FF, n_bounces):
    """Total radiosity leaving every patch after `n_bounces` interreflections."""
    B = alb * E_direct
    total = B.clone()
    for _ in range(max(0, n_bounces - 1)):
        B = alb * (FF @ B)
        total = total + B
    return total


# --------------------------------------------------------------------------- #
def direct_irradiance(P, N, sc, glass, st, cfg, split=False):
    """Sun + moon + window-as-area-light irradiance at points P with normals N."""
    dev = P.device
    E = torch.zeros_like(P)
    beam = torch.zeros_like(P)
    sun_dir = torch.tensor(np.asarray(st["sun_dir"], np.float32), device=dev)
    moon_dir = torch.tensor(np.asarray(st["moon_dir"], np.float32), device=dev)
    sun_rgb = torch.tensor(np.asarray(st["sun_rgb"], np.float32), device=dev)
    moon_rgb = torch.tensor(np.asarray(st["moon_rgb"], np.float32), device=dev)
    sky_rgb = torch.tensor(np.asarray(st["sky_rgb"], np.float32), device=dev)
    sunE = float(st["sun_E"])
    moonE = float(st["moon_E"])
    skyE = float(st["sky_E"])

    cone = math.hypot(sc.sun_angular_radius, sc.glass_scatter_rad)
    direct_frac = 1.0 - sc.glass_diffuse_frac
    for (d, Ei, rgb, ar) in ((sun_dir, sunE, sun_rgb, sc.sun_angular_radius),
                             (moon_dir, moonE, moon_rgb, sc.moon_angular_radius)):
        if Ei <= 0 or float(d[2]) >= 0:         # below horizon, or behind the wall
            continue
        cosN = (N * d).sum(-1).clamp_min(0.0)
        if float(cosN.max()) <= 0:
            continue
        c = math.hypot(ar, sc.glass_scatter_rad)
        T = beam_transmittance(P, d, sc, glass, cfg["shadow_samples"], c)
        contrib = T * (Ei * direct_frac) * rgb * cosN[..., None]
        E = E + contrib
        beam = beam + contrib

    # the glass re-emits the sky, plus the scattered part of the direct beam
    exterior = skyE * 0.5 * sky_rgb
    for (d, Ei, rgb) in ((sun_dir, sunE, sun_rgb), (moon_dir, moonE, moon_rgb)):
        if Ei > 0 and float(d[2]) < 0:
            exterior = exterior + Ei * (-float(d[2])) * sc.glass_diffuse_frac * rgb
    E = E + window_area_light(P, N, sc, glass, exterior, cfg["area_samples"])
    return (E, beam) if split else E


def shade_faces(face, P, sc, dev):
    """Per-face albedo with a little procedural stone so surfaces are not flat."""
    alb = torch.zeros_like(P)
    cols = [sc.albedo_floor, sc.albedo_ceiling, sc.albedo_wall,
            sc.albedo_wall, sc.albedo_wall, sc.albedo_wall]
    for i, c in enumerate(cols):
        m = face == i
        if m.any():
            alb[m] = torch.tensor(c, dtype=torch.float32, device=dev)
    # flagstone joints on the floor
    fm = face == 0
    if fm.any():
        gx = torch.remainder(P[..., 0][fm] / 0.85, 1.0)
        gz = torch.remainder(P[..., 2][fm] / 0.85, 1.0)
        joint = ((gx < 0.035) | (gx > 0.965) | (gz < 0.035) | (gz > 0.965)).float()
        mottle = 0.88 + 0.12 * torch.sin(P[..., 0][fm] * 2.7) * torch.cos(
            P[..., 2][fm] * 3.1)
        alb[fm] = alb[fm] * (mottle * (1 - 0.45 * joint))[..., None]
    # faint horizontal ashlar courses on the walls
    wm = (face >= 2)
    if wm.any():
        band = torch.remainder(P[..., 1][wm] / 0.62, 1.0)
        line = ((band < 0.03) | (band > 0.97)).float()
        alb[wm] = alb[wm] * (1.0 - 0.22 * line)[..., None]
    return alb


# --------------------------------------------------------------------------- #
def analytic_ambient(st, sc, glass, k, device=DEV):
    """The browser viewer's stand-in for the 4-bounce radiosity.

    Classical average-interreflection formula: all the flux that gets through
    the glass is assumed to spread over the room and bounce, giving a uniform
    fill of (flux * rho/(1-rho)) / A_total, tinted by the window's mean
    transmittance and scaled by a constant `k` fitted offline.
    """
    tau = glass.tau.reshape(-1, 3)
    ap = glass.ap.reshape(-1)
    mean_tau = tau[ap > 0.5].mean(0)
    A_win = sc.win_w * sc.win_h
    A_tot = (2 * (sc.x1 - sc.x0) * (sc.z1 - sc.z0)
             + 2 * (sc.x1 - sc.x0) * (sc.y1 - sc.y0)
             + 2 * (sc.z1 - sc.z0) * (sc.y1 - sc.y0))
    rho = 0.52
    e = (float(st["sun_E"]) * float(st["sun_cos_window"])
         + float(st["moon_E"]) * float(st["moon_cos_window"])
         + 0.5 * float(st["sky_E"]))
    flux = e * A_win * float(mean_tau.mean())
    tint = mean_tau / mean_tau.max().clamp_min(1e-6)
    return tint * (k * flux * (rho / (1 - rho)) / A_tot)


def render(design_glass, st, sc=SCENE, cfg=None, device=DEV):
    cfg = {**dict(shadow_samples=12, area_samples=64, patch_n=20,
                  indirect_div=4, gloss=True, ambient="radiosity",
                  ambient_k=0.6064), **(cfg or {})}
    glass = design_glass
    cam = sc.camera
    Wp, Hp = cam.width, cam.height
    eye, fwd, right, up = cam.basis()
    eye_t = torch.tensor(eye, dtype=torch.float32, device=device)

    # ---- primary rays ----
    tanx = math.tan(math.radians(cam.fov_h_deg) / 2)
    tany = tanx * Hp / Wp
    px = (torch.arange(Wp, device=device).float() + 0.5) / Wp * 2 - 1
    py = 1 - (torch.arange(Hp, device=device).float() + 0.5) / Hp * 2
    PX, PY = torch.meshgrid(px, py, indexing="xy")
    D = (torch.tensor(fwd, dtype=torch.float32, device=device)
         + torch.tensor(right, dtype=torch.float32, device=device) * (PX * tanx)[..., None]
         + torch.tensor(up, dtype=torch.float32, device=device) * (PY * tany)[..., None])
    D = D / torch.linalg.norm(D, dim=-1, keepdim=True)

    t, face = box_exit(eye_t, D, sc)
    P = eye_t + t[..., None] * D
    N = FACE_NORMALS.to(device)[face]

    # ---- is this pixel looking at the glass? ----
    u, v = window_uv(P, sc)
    in_ap = (face == 4) & (glass.sample(u, v, "ap")[..., 0] > 0.5)
    tau_here = glass.sample(u, v, "tau")
    is_glass = in_ap & (tau_here.max(-1).values > 1e-4)

    # ---- direct + indirect on the surfaces ----
    E, beam = direct_irradiance(P.reshape(-1, 3), N.reshape(-1, 3), sc, glass, st,
                                cfg, split=True)
    E = E.reshape(Hp, Wp, 3)
    beam = beam.reshape(Hp, Wp, 3)

    if cfg["ambient"] == "analytic":
        # what the browser viewer does
        ind = analytic_ambient(st, sc, glass, cfg["ambient_k"], device)
        ind = ind.view(1, 1, 3).expand(Hp, Wp, 3)
    else:
        # 4-bounce patch radiosity: the offline reference
        Pp, Np, Ap, albp, FF = patch_system(sc, cfg["patch_n"], device)
        Ep = direct_irradiance(
            Pp, Np, sc, glass, st,
            {**cfg, "shadow_samples": max(6, cfg["shadow_samples"] // 2)})
        B = radiosity(Ep, albp, FF, getattr(sc, "n_bounces", 4))

        dv = cfg["indirect_div"]
        Ps = P[::dv, ::dv].reshape(-1, 3)
        Ns = N[::dv, ::dv].reshape(-1, 3)
        ind = torch.zeros_like(Ps)
        step = 256
        for i in range(0, Pp.shape[0], step):
            Wv = Pp[i:i + step][None] - Ps[:, None]
            r2 = (Wv * Wv).sum(-1).clamp_min(1e-4)
            r = r2.sqrt()
            wd = Wv / r[..., None]
            ci = (wd * Ns[:, None]).sum(-1).clamp_min(0)
            cj = (-wd * Np[i:i + step][None]).sum(-1).clamp_min(0)
            ff = ci * cj / r2 * Ap[i:i + step][None] / math.pi
            ind = ind + (ff[..., None] * B[i:i + step][None]).sum(1)
        ind = ind.reshape(P[::dv, ::dv].shape)
        ind = torch.nn.functional.interpolate(
            ind.permute(2, 0, 1)[None], size=(Hp, Wp), mode="bilinear",
            align_corners=False)[0].permute(1, 2, 0)

    albedo = shade_faces(face.reshape(-1), P.reshape(-1, 3), sc, device).reshape(Hp, Wp, 3)
    radiance = albedo * (E + ind) / math.pi

    # ---- glossy floor reflecting the window ----
    if cfg["gloss"]:
        fm = face == 0
        if fm.any():
            R = D.clone()
            R[..., 1] = -R[..., 1]
            # Schlick Fresnel: polished stone mirrors strongly only at grazing
            cos_v = (-D[..., 1]).clamp(0, 1)
            fres = 0.04 + 0.96 * (1.0 - cos_v) ** 5
            # Smith GGX shadowing-masking. Without it, Fresnel alone drives the
            # grazing reflection towards 1.0 and the floor behaves like a
            # mirror; on a rough surface most of those microfacets are occluded.
            a2 = sc.floor_gloss_alpha ** 2
            g1 = 2 * cos_v / (cos_v + torch.sqrt(a2 + (1 - a2) * cos_v * cos_v)
                              ).clamp_min(1e-6)
            fres = fres * g1.clamp(0, 1)
            tz = (sc.z0 - P[..., 2]) / R[..., 2].clamp(max=-1e-6)
            Q = P + tz[..., None] * R
            uu, vv = window_uv(Q, sc)
            # No hard aperture test here. The blurred tau lookup already
            # returns zero outside the opening, so letting the kernel straddle
            # the edge is what gives the reflection a soft silhouette; clipping
            # the *region* instead pins a razor-sharp rectangle on the floor
            # however much the radiance inside it is blurred.
            hit = tz > 0
            ext = torch.zeros(3, device=device)
            for key, dkey, rkey in (("sun_E", "sun_dir", "sun_rgb"),
                                    ("moon_E", "moon_dir", "moon_rgb")):
                dz = float(np.asarray(st[dkey])[2])
                if float(st[key]) > 0 and dz < 0:
                    ext = ext + float(st[key]) * (-dz) * torch.tensor(
                        np.asarray(st[rkey], np.float32), device=device)
            ext = ext + float(st["sky_E"]) * 0.5 * torch.tensor(
                np.asarray(st["sky_rgb"], np.float32), device=device)
            # Rough dielectric lobe. The footprint grows with the reflected
            # path length, is stretched along the view direction (grazing
            # reflections smear), and is Gaussian-weighted. Taking too few
            # taps across a wide footprint produces ghost copies of the window
            # rather than a blur, which is why this needs ~20 of them.
            blur = sc.floor_gloss_rough * tz
            tsum = torch.zeros_like(radiance)
            wsum = 0.0
            NS = sc.floor_gloss_taps
            for k in range(NS):
                a = 2.399963 * k
                rr = math.sqrt((k + 0.5) / NS)
                w = math.exp(-2.0 * rr * rr)
                tsum = tsum + w * glass.sample(
                    uu + rr * math.cos(a) * blur / (sc.wx1 - sc.wx0),
                    vv + rr * math.sin(a) * blur * sc.floor_gloss_aniso
                    / (sc.wy1 - sc.wy0), "tau")
                wsum += w
            spec = (tsum / wsum) * ext
            m = fm & hit
            k_s = (sc.floor_gloss * fres)[..., None]
            # energy conservation: what reflects specularly does not diffuse
            radiance = torch.where(m[..., None],
                                   radiance * (1.0 - k_s) + spec * k_s,
                                   radiance)

    # ---- the window itself, seen from inside ----
    ext = torch.zeros(3, device=device)
    for key, dkey, rkey in (("sun_E", "sun_dir", "sun_rgb"),
                            ("moon_E", "moon_dir", "moon_rgb")):
        dz = float(np.asarray(st[dkey])[2])
        if float(st[key]) > 0 and dz < 0:
            ext = ext + float(st[key]) * (-dz) * torch.tensor(
                np.asarray(st[rkey], np.float32), device=device)
    sky_ext = float(st["sky_E"]) * 0.5 * torch.tensor(
        np.asarray(st["sky_rgb"], np.float32), device=device)
    glass_rad = tau_here * (ext + sky_ext) / math.pi
    radiance = torch.where(is_glass[..., None], glass_rad, radiance)

    return radiance, {"face": face, "is_glass": is_glass, "P": P, "N": N,
                      "E_direct": E, "E_beam": beam, "E_indirect": ind,
                      "albedo": albedo, "depth": t, "view_dir": D}


# --------------------------------------------------------------------------- #
def tonemap(lin, exposure):
    x = (lin * exposure).clamp_min(0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    x = (x * (a * x + b)) / (x * (c * x + d) + e)
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def render_time(glass, t_hours, mode="fixed", sc=SCENE, cfg=None, site=sunsky.SITE):
    st = sunsky.state(float(t_hours), site)
    lin, aux = render(glass, st, sc, cfg)
    ev = float(sunsky.cinematic_ev(st)) if mode == "cinematic" else 0.0
    exp = EXPOSURE_FIXED * (2.0 ** ev)
    img = tonemap(lin, exp)
    meta = {
        "t_hours": float(t_hours), "exposure_mode": mode,
        "exposure_fixed": EXPOSURE_FIXED, "cinematic_ev_stops": round(ev, 3),
        "sun_alt": round(float(st["sun_alt"]), 3), "sun_az": round(float(st["sun_az"]), 3),
        "moon_alt": round(float(st["moon_alt"]), 3), "moon_az": round(float(st["moon_az"]), 3),
        "sun_E": float(st["sun_E"]), "moon_E": float(st["moon_E"]),
        "sky_E": float(st["sky_E"]), "dominant": str(st["dominant"]),
        "sun_hits_window": bool(st["sun_E"] > 0 and st["sun_dir"][2] < 0),
        "moon_hits_window": bool(st["moon_E"] > 0 and st["moon_dir"][2] < 0),
        "mean_linear_radiance": float(lin.mean()),
    }
    return img, lin, aux, meta


def to_png(img):
    a = (img.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    return cv2.cvtColor(a, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="rose_celestial")
    ap.add_argument("--times", nargs="+", type=float, default=[8.5, 12.9, 18.6, 1.0])
    ap.add_argument("--mode", default="fixed", choices=["fixed", "cinematic"])
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shadow-samples", type=int, default=12)
    ap.add_argument("--area-samples", type=int, default=64)
    args = ap.parse_args()

    sc = Scene()
    sc.camera.width = args.width
    sc.camera.height = int(round(args.width * 9 / 16))
    glass = Glass(args.design)
    out = args.out or os.path.join(ROOT, "outputs", "renders", args.design)
    os.makedirs(out, exist_ok=True)
    cfg = dict(shadow_samples=args.shadow_samples, area_samples=args.area_samples)
    metas = []
    for t in args.times:
        t0 = time.time()
        img, lin, aux, meta = render_time(glass, t, args.mode, sc, cfg)
        meta["seconds"] = round(time.time() - t0, 2)
        meta["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        name = f"t{t:05.2f}_{args.mode}".replace(".", "p")
        cv2.imwrite(os.path.join(out, name + ".png"), to_png(img))
        metas.append(meta)
        print(f"t={t:5.2f} {meta['dominant']:>4} sunalt={meta['sun_alt']:6.2f} "
              f"sunE={meta['sun_E']:.4f} moonE={meta['moon_E']:.2e} "
              f"EV={meta['cinematic_ev_stops']:5.2f} "
              f"mean={meta['mean_linear_radiance']:.5f} ({meta['seconds']}s)")
    with open(os.path.join(out, f"meta_{args.mode}.json"), "w") as f:
        json.dump({"scene": sc.as_dict(), "site": sunsky.SITE, "frames": metas},
                  f, indent=1)


if __name__ == "__main__":
    main()
