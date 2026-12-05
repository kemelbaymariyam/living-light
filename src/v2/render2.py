"""Living Light v2 - renderer.

What changed from v1, and why:

  * GEOMETRY. A sphere-traced SDF chapel (sdf2.py) instead of six planes, so
    the room has a vault, pilasters, a blind arcade, a string course, a moulded
    window surround and a sanctuary step. Because the camera never moves, the
    whole primary G-buffer (position, normal, material, ambient occlusion) is
    time-invariant and is traced ONCE and reused for every frame.

  * THE WINDOW IS A WINDOW, NOT A LAMP. v1 gave the glass a radiance of
    tau * (total illuminance) / pi, which made it a uniform panel that glowed
    the same way whatever was behind it. v2 shades it as
        L = tau(u,v) * L_exterior(ray direction)
    where L_exterior is an actual sky radiance field containing the sun and
    moon discs. So the glass brightens where the sky behind it is bright, the
    solar disc becomes *visible through the coloured glass* when the geometry
    puts it there, and it is occluded by the lead lines for free. Antique glass
    diffuses, so the disc is softened by the cell's own scatter coefficient.

  * ARCHITECTURAL SHADOWING. The direct beam still gets its colour from the
    analytic double-aperture test through the glass, but is now additionally
    multiplied by an SDF soft shadow, so pilasters and the step occlude it.

  * INTERREFLECTION. Patches are placed on the real nave surfaces (floor, side
    walls, vault, end walls) rather than a box, and the per-pixel gather is
    modulated by SDF ambient occlusion to account for the relief the patch set
    does not represent. Documented approximation.

Render passes are separable (`--passes`) so the floor reflection, the direct
transmission and the indirect can be inspected on their own.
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
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)

import sunsky                                        # noqa: E402
import sdf2                                          # noqa: E402
from scene2 import Scene2, SCENE2                    # noqa: E402
from glass_asset import srgb_to_linear               # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EXPOSURE_FIXED = 26.0        # chosen on rendered images: bright interior while the
                             # glass keeps its colour under the hue-preserving curve
LUM = torch.tensor([0.2126, 0.7152, 0.0722])


# --------------------------------------------------------------------------- #
class Glass2:
    """v2 glass: transmittance, surface normals, per-cell scatter."""

    def __init__(self, design, device=DEV, max_width=1536):
        gd = os.path.join(ROOT, "outputs", "v2", "glass", design)
        rgba = cv2.cvtColor(cv2.imread(os.path.join(gd, "glass_rgba.png"),
                                       cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        surf = cv2.cvtColor(cv2.imread(os.path.join(gd, "glass_surface.png"),
                                       cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        if rgba.shape[1] > max_width:
            h = int(round(max_width * rgba.shape[0] / rgba.shape[1]))
            rgba = cv2.resize(rgba, (max_width, h), interpolation=cv2.INTER_AREA)
            surf = cv2.resize(surf, (max_width, h), interpolation=cv2.INTER_AREA)
        t = srgb_to_linear(rgba[..., :3]) * (rgba[..., 3:4] / 255.0)
        self.tau = torch.tensor(t, dtype=torch.float32, device=device)
        self.open = torch.tensor(rgba[..., 3:4] / 255.0, dtype=torch.float32, device=device)
        self.ap = torch.tensor(surf[..., 3] / 255.0, dtype=torch.float32, device=device)
        from glass2 import WAVE_AMPL
        nx = (surf[..., 0].astype(np.float32) / 255.0 - 0.5) * 2 * WAVE_AMPL
        ny = (surf[..., 1].astype(np.float32) / 255.0 - 0.5) * 2 * WAVE_AMPL
        nz = np.sqrt(np.maximum(1 - nx ** 2 - ny ** 2, 1e-4))
        self.nrm = torch.tensor(np.stack([nx, ny, nz], -1), dtype=torch.float32, device=device)
        self.scatter = torch.tensor(surf[..., 2] / 255.0, dtype=torch.float32, device=device)
        self.H, self.W = self.tau.shape[:2]
        self.design = design
        self.palette = json.load(open(os.path.join(gd, "palette.json")))

    def _samp(self, src, u, v):
        x = (u * (self.W - 1)).clamp(0, self.W - 1)
        y = ((1 - v) * (self.H - 1)).clamp(0, self.H - 1)
        x0, y0 = x.floor().long(), y.floor().long()
        x1 = (x0 + 1).clamp(max=self.W - 1)
        y1 = (y0 + 1).clamp(max=self.H - 1)
        fx, fy = (x - x0.float())[..., None], (y - y0.float())[..., None]
        v00, v10 = src[y0, x0], src[y0, x1]
        v01, v11 = src[y1, x0], src[y1, x1]
        return (v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy)
                + v01 * (1 - fx) * fy + v11 * fx * fy)

    def sample(self, u, v, what="tau"):
        src = {"tau": self.tau, "open": self.open, "ap": self.ap[..., None],
               "nrm": self.nrm, "scatter": self.scatter[..., None]}[what]
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        return self._samp(src, u, v) * inside[..., None]


def window_uv(P, sc):
    return ((P[..., 0] - sc.wx0) / (sc.wx1 - sc.wx0),
            (P[..., 1] - sc.wy0) / (sc.wy1 - sc.wy0))


# --------------------------------------------------------------------------- #
# exterior radiance: the sky, with the sun and moon actually in it
# --------------------------------------------------------------------------- #
def sky_radiance(d, st, sc, moon_on=True):
    """Radiance arriving from direction `d` (unit, pointing away from the room).

    Normalised so that the sky term's horizontal illuminance equals sunsky's
    sky_E: with gradient g = 0.8 + 0.6*(1 - cos(theta)), integral g cos dw = pi.
    The sun and moon are real discs of radiance E / solid_angle, so they are
    ~4e5 times brighter than the sky and will clip and bloom, as they should.
    """
    dev = d.device
    up = d[..., 1]
    sky_rgb = torch.tensor(np.asarray(st["sky_rgb"], np.float32), device=dev)
    sky_rgb = sky_rgb / (sky_rgb * LUM.to(dev)).sum().clamp_min(1e-6)
    grad = 0.8 + 0.6 * (1.0 - up.clamp(0, 1))
    L = (float(st["sky_E"]) / math.pi) * grad[..., None] * sky_rgb

    # ground outside the window (lit by sun+sky), seen when looking downwards
    gE = float(st["sky_E"]) + float(st["sun_E"]) * max(math.sin(math.radians(
        float(st["sun_alt"]))), 0.0)
    ground = (0.22 * gE / math.pi) * torch.tensor([1.0, 0.95, 0.86], device=dev)
    L = torch.where((up < 0)[..., None], ground.expand_as(L), L)

    for name, ang_r, on in (("sun", sc.sun_angular_radius, True),
                            ("moon", sc.moon_angular_radius, moon_on)):
        E = float(st[f"{name}_E"])
        if E <= 0 or not on:
            continue
        sd = torch.tensor(np.asarray(st[f"{name}_dir"], np.float32), device=dev)
        rgb = torch.tensor(np.asarray(st[f"{name}_rgb"], np.float32), device=dev)
        rgb = rgb / (rgb * LUM.to(dev)).sum().clamp_min(1e-6)
        cosang = (d * sd).sum(-1).clamp(-1, 1)
        ang = torch.arccos(cosang)
        omega = math.pi * ang_r ** 2
        # soft-edged disc: full brightness inside 0.75 r, fading to 1.25 r
        disc = 1.0 - ((ang - ang_r * 0.75) / (ang_r * 0.5)).clamp(0, 1)
        L = L + disc[..., None] * (E / omega) * rgb
        # aureole: forward-scattered light around the disc
        glow = 0.016 * E / (ang.clamp_min(ang_r) ** 1.55 + 1e-4)
        L = L + glow[..., None] * rgb * 0.05
    return L


# --------------------------------------------------------------------------- #
# patches on the real nave surfaces
# --------------------------------------------------------------------------- #
_CACHE = {}


def patch_system(sc, nz=14, nu=12, device=DEV):
    key = ("patches", nz, nu, sc.depth, sc.half_width, sc.springing, sc.rise)
    if key in _CACHE:
        return _CACHE[key]
    P, N, A, alb = [], [], [], []
    zc = (torch.arange(nz, device=device).float() + 0.5) / nz * sc.depth
    dz = sc.depth / nz

    def add(p, n, a, al):
        P.append(p); N.append(n); A.append(a); alb.append(al)

    T = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
    # floor - but only where the sanctuary step is not standing on it
    xs = (torch.arange(nu, device=device).float() + 0.5) / nu * 2 * sc.half_width - sc.half_width
    gx, gz = torch.meshgrid(xs, zc, indexing="ij")
    fx, fz = gx.reshape(-1), gz.reshape(-1)
    keep = fz > sc.step_depth
    k = int(keep.sum())
    add(torch.stack([fx[keep], torch.zeros(k, device=device), fz[keep]], -1),
        T([0, 1, 0]).expand(k, 3),
        torch.full((k,), (2 * sc.half_width / nu) * dz, device=device),
        T(sc.albedo_floor).expand(k, 3))
    # the step's top surface, which catches a good share of the light pool, and
    # its riser. Without these the enclosure loses a third of the window's flux.
    nzs = max(2, int(round(sc.step_depth / dz)))
    zs = (torch.arange(nzs, device=device).float() + 0.5) / nzs * sc.step_depth
    gx2, gz2 = torch.meshgrid(xs, zs, indexing="ij")
    k = gx2.numel()
    add(torch.stack([gx2.reshape(-1), torch.full((k,), sc.step_h, device=device),
                     gz2.reshape(-1)], -1),
        T([0, 1, 0]).expand(k, 3),
        torch.full((k,), (2 * sc.half_width / nu) * (sc.step_depth / nzs), device=device),
        T(sc.albedo_stone).expand(k, 3))
    nyr = 3
    yr = (torch.arange(nyr, device=device).float() + 0.5) / nyr * sc.step_h
    gx3, gy3 = torch.meshgrid(xs, yr, indexing="ij")
    k = gx3.numel()
    add(torch.stack([gx3.reshape(-1), gy3.reshape(-1),
                     torch.full((k,), sc.step_depth, device=device)], -1),
        T([0, 0, 1]).expand(k, 3),
        torch.full((k,), (2 * sc.half_width / nu) * (sc.step_h / nyr), device=device),
        T(sc.albedo_stone).expand(k, 3))
    # side walls up to the springing
    ys = (torch.arange(nu, device=device).float() + 0.5) / nu * sc.springing
    gy, gz2 = torch.meshgrid(ys, zc, indexing="ij")
    n = gy.numel()
    for sx in (-1.0, 1.0):
        add(torch.stack([torch.full((n,), sx * sc.half_width, device=device),
                         gy.reshape(-1), gz2.reshape(-1)], -1),
            T([-sx, 0, 0]).expand(n, 3),
            torch.full((n,), (sc.springing / nu) * dz, device=device),
            T(sc.albedo_wall).expand(n, 3))
    # vault, parametrised by arc angle
    aR = math.atan2(sc.apex - sc.springing, sc.arc_c)
    th = (torch.arange(nu, device=device).float() + 0.5) / nu * aR
    gt, gz3 = torch.meshgrid(th, zc, indexing="ij")
    n = gt.numel()
    for sx in (1.0, -1.0):
        px = sx * (-sc.arc_c + sc.arc_R * torch.cos(gt.reshape(-1)))
        py = sc.springing + sc.arc_R * torch.sin(gt.reshape(-1))
        nx = -sx * torch.cos(gt.reshape(-1))
        ny = -torch.sin(gt.reshape(-1))
        add(torch.stack([px, py, gz3.reshape(-1)], -1),
            torch.stack([nx, ny, torch.zeros_like(nx)], -1),
            torch.full((n,), (aR * sc.arc_R / nu) * dz, device=device),
            T(sc.albedo_vault).expand(n, 3))
    # end walls
    for zz, nn in ((0.0, 1.0), (sc.depth, -1.0)):
        gx2, gy2 = torch.meshgrid(xs, (torch.arange(nu, device=device).float() + 0.5)
                                  / nu * sc.apex, indexing="ij")
        m = sdf2.vault2d(gx2.reshape(-1), gy2.reshape(-1), sc) < 0
        if zz == 0.0:
            m = m & (sdf2.lancet2d(gx2.reshape(-1), gy2.reshape(-1), sc) > 0)
        k = int(m.sum())
        if k == 0:
            continue
        add(torch.stack([gx2.reshape(-1)[m], gy2.reshape(-1)[m],
                         torch.full((k,), zz, device=device)], -1),
            T([0, 0, nn]).expand(k, 3),
            torch.full((k,), (2 * sc.half_width / nu) * (sc.apex / nu), device=device),
            T(sc.albedo_wall).expand(k, 3))

    P = torch.cat(P); N = torch.cat(N); A = torch.cat(A); alb = torch.cat(alb)
    m = P.shape[0]
    FF = torch.zeros((m, m), device=device)
    for i in range(0, m, 512):
        W = P[None] - P[i:i + 512, None]
        r2 = (W * W).sum(-1).clamp_min(1e-5)
        wd = W / r2.sqrt()[..., None]
        ci = (wd * N[i:i + 512, None]).sum(-1).clamp_min(0)
        cj = (-wd * N[None]).sum(-1).clamp_min(0)
        FF[i:i + 512] = ci * cj / r2 * A[None] / math.pi
    FF.fill_diagonal_(0.0)
    _CACHE[key] = (P, N, A, alb, FF)
    return _CACHE[key]


def radiosity(E, alb, FF, n):
    B = alb * E
    tot = B.clone()
    for _ in range(max(0, n - 1)):
        B = alb * (FF @ B)
        tot = tot + B
    return tot


# --------------------------------------------------------------------------- #
def beam_transmittance(P, d, sc, glass, n_samples, cone):
    """Colour picked up crossing the glass, with the stone reveal clipping it."""
    acc = torch.zeros((*P.shape[:-1], 3), device=P.device)
    base = d / d.norm()
    tmp = torch.tensor([0.0, 1.0, 0.0], device=P.device)
    if abs(float(base[1])) > 0.9:
        tmp = torch.tensor([1.0, 0.0, 0.0], device=P.device)
    t1 = torch.cross(base, tmp, dim=-1); t1 = t1 / t1.norm()
    t2 = torch.cross(base, t1, dim=-1)
    for k in range(n_samples):
        r = math.sqrt((k + 0.5) / n_samples) * cone
        a = 2.399963 * k
        dd = base + t1 * (r * math.cos(a)) + t2 * (r * math.sin(a))
        dd = dd / dd.norm()
        s_in = -P[..., 2] / dd[2]
        Qi = P + s_in[..., None] * dd
        Qo = P + ((-sc.wall_thickness - P[..., 2]) / dd[2])[..., None] * dd
        ui, vi = window_uv(Qi, sc)
        uo, vo = window_uv(Qo, sc)
        acc = acc + glass.sample(ui, vi, "tau") * glass.sample(uo, vo, "ap") \
            * (s_in > 0)[..., None]
    return acc / n_samples


def window_area_light(P, N, sc, glass, radiance, n=10):
    out = torch.zeros((*P.shape[:-1], 3), device=P.device)
    if float(radiance.max()) <= 0:
        return out
    dA = (sc.wx1 - sc.wx0) * (sc.wy1 - sc.wy0) / (n * n)
    idx = torch.arange(n * n, device=P.device)
    us = ((idx % n).float() + 0.5) / n
    vs = ((idx // n).float() + 0.5) / n
    taus = glass.sample(us, vs, "tau")
    qx = sc.wx0 + us * (sc.wx1 - sc.wx0)
    qy = sc.wy0 + vs * (sc.wy1 - sc.wy0)
    for i in range(0, n * n, 16):
        Q = torch.stack([qx[i:i + 16], qy[i:i + 16], torch.zeros_like(qx[i:i + 16])], -1)
        W = Q.view(*([1] * (P.dim() - 1)), -1, 3) - P[..., None, :]
        r2 = (W * W).sum(-1).clamp_min(1e-6)
        wd = W / r2.sqrt()[..., None]
        ci = (wd * N[..., None, :]).sum(-1).clamp_min(0)
        cj = (-wd[..., 2]).clamp_min(0)
        ff = ci * cj / r2 * dA / math.pi
        out = out + (ff[..., None] * taus[i:i + 16]).sum(-2)
    return out * radiance


# --------------------------------------------------------------------------- #
# the time-invariant G-buffer: traced once, reused for every frame
# --------------------------------------------------------------------------- #
def gbuffer(sc, glass, device=DEV):
    key = ("gbuf", sc.camera.width, sc.camera.height, sc.depth, sc.half_width,
           sc.win_w, sc.win_h, sc.win_sill, tuple(sc.camera.eye), tuple(sc.camera.target),
           sc.camera.fov_h_deg, glass.design)
    if key in _CACHE:
        return _CACHE[key]
    cam = sc.camera
    Wp, Hp = cam.width, cam.height
    eye, fwd, right, up = cam.basis()
    E = torch.tensor(eye, dtype=torch.float32, device=device)
    tanx = math.tan(math.radians(cam.fov_h_deg) / 2)
    tany = tanx * Hp / Wp
    px = (torch.arange(Wp, device=device).float() + 0.5) / Wp * 2 - 1
    py = 1 - (torch.arange(Hp, device=device).float() + 0.5) / Hp * 2
    PX, PY = torch.meshgrid(px, py, indexing="xy")
    D = (torch.tensor(fwd, dtype=torch.float32, device=device)
         + torch.tensor(right, dtype=torch.float32, device=device) * (PX * tanx)[..., None]
         + torch.tensor(up, dtype=torch.float32, device=device) * (PY * tany)[..., None])
    D = D / D.norm(dim=-1, keepdim=True)

    t_arch, _ = sdf2.march(E, D, sc)
    # the glass sheet itself lives at z = 0 and the SDF marches straight past it
    t_glass = torch.where(D[..., 2] < -1e-6, -E[2] / D[..., 2].clamp(max=-1e-6),
                          torch.full_like(t_arch, 1e9))
    Qg = E + t_glass[..., None] * D
    ug, vg = window_uv(Qg, sc)
    in_ap = (glass.sample(ug, vg, "ap")[..., 0] > 0.5) & (t_glass > 0)
    open_here = glass.sample(ug, vg, "open")[..., 0] > 0.35
    sees_glass = in_ap & open_here & (t_glass < t_arch)
    sees_lead = in_ap & (~open_here) & (t_glass < t_arch)

    t = torch.where(sees_glass | sees_lead, t_glass, t_arch)
    P = E + t[..., None] * D
    N = sdf2.normal(P, sc)
    N = torch.where((sees_glass | sees_lead)[..., None],
                    torch.tensor([0.0, 0.0, 1.0], device=device).expand_as(N), N)
    M = sdf2.material(P, N, sc)
    M = torch.where(sees_lead, torch.full_like(M, 3.0), M)
    AO = sdf2.ao(P, N, sc)
    AO = torch.where(sees_glass | sees_lead, torch.ones_like(AO), AO)

    # does a ray crossing the glass clear the outer face of the reveal?
    Qo = E + ((-sc.wall_thickness - E[2]) / D[..., 2].clamp(max=-1e-6))[..., None] * D
    uo, vo = window_uv(Qo, sc)
    exits = (glass.sample(uo, vo, "ap")[..., 0] > 0.5) & sees_glass

    alb = torch.zeros_like(P)
    for mid, c in ((0, sc.albedo_floor), (1, sc.albedo_wall), (2, sc.albedo_vault),
                   (3, sc.albedo_stone), (4, sc.albedo_stone)):
        m = M.long() == mid
        if m.any():
            alb[m] = torch.tensor(c, dtype=torch.float32, device=device)
    # flagstones and ashlar courses
    fm = M.long() == 0
    if fm.any():
        gx = torch.remainder(P[..., 0][fm] / 0.78, 1.0)
        gz = torch.remainder(P[..., 2][fm] / 0.78, 1.0)
        joint = ((gx < 0.030) | (gx > 0.970) | (gz < 0.030) | (gz > 0.970)).float()
        mot = 0.90 + 0.10 * torch.sin(P[..., 0][fm] * 3.1) * torch.cos(P[..., 2][fm] * 2.3)
        alb[fm] = alb[fm] * (mot * (1 - 0.42 * joint))[..., None]
    wm = (M.long() == 1) | (M.long() == 2)
    if wm.any():
        band = torch.remainder(P[..., 1][wm] / 0.58, 1.0)
        line = ((band < 0.028) | (band > 0.972)).float()
        alb[wm] = alb[wm] * (1.0 - 0.14 * line)[..., None]

    out = dict(D=D, t=t, P=P, N=N, M=M, AO=AO, albedo=alb, eye=E,
               sees_glass=sees_glass, sees_lead=sees_lead, exits=exits,
               ug=ug, vg=vg)
    _CACHE[key] = out
    return out


def _aces(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0, 1)


def tonemap(lin, exposure, desat_start=0.80):
    """Hue-preserving filmic tone map.

    Applying ACES per channel is what made the glass go pale as soon as the
    exposure was raised enough to show the room: once two channels saturate,
    the cell loses its colour. Here the curve is applied to *luminance* and the
    chromaticity is carried through unchanged, with a deliberate desaturation
    confined to the top of the range so that only genuinely over-bright things
    - the solar disc - burn out to white.
    """
    x = (lin * exposure).clamp_min(0)
    L = (x * LUM.to(x.device)).sum(-1, keepdim=True).clamp_min(1e-8)
    Lt = _aces(L)
    c = x / L
    w = (((Lt - desat_start) / (1.0 - desat_start)).clamp(0, 1)) ** 2
    c = c * (1 - w) + w
    y = (Lt * c).clamp(0, 1)
    return torch.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055)


def _gauss1d(sigma, device):
    r = max(1, int(round(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).view(1, 1, 1, -1)


def _blur(x, sigma):
    """Separable Gaussian. A box filter here is what turned the solar disc
    into a square."""
    k = _gauss1d(sigma, x.device)
    c = x.shape[1]
    kh = k.expand(c, 1, 1, k.shape[-1])
    kv = k.view(1, 1, -1, 1).expand(c, 1, k.shape[-1], 1)
    r = k.shape[-1] // 2
    x = torch.nn.functional.conv2d(
        torch.nn.functional.pad(x, (r, r, 0, 0), mode="replicate"), kh, groups=c)
    x = torch.nn.functional.conv2d(
        torch.nn.functional.pad(x, (0, 0, r, r), mode="replicate"), kv, groups=c)
    return x


def bloom(lin, sc, threshold=1.6):
    """Glare around anything far brighter than the exposure can hold.

    A pyramid of Gaussian blurs, so the solar disc gets a round corona that
    keeps the colour of whichever glass cell it is shining through.
    """
    if sc.bloom_strength <= 0:
        return lin
    H, W = lin.shape[:2]
    bright = (lin - threshold / max(EXPOSURE_FIXED, 1e-6)).clamp_min(0)
    x = bright.permute(2, 0, 1)[None]
    acc = torch.zeros_like(x)
    w, tot = 1.0, 0.0
    cur = x
    for lvl in range(4):
        if lvl > 0:
            cur = torch.nn.functional.avg_pool2d(cur, 2)
        b = _blur(cur, 2.2)
        acc = acc + w * torch.nn.functional.interpolate(
            b, size=(H, W), mode="bilinear", align_corners=False)
        tot += w
        w *= 0.8
    return lin + sc.bloom_strength * (acc / tot)[0].permute(1, 2, 0)


# --------------------------------------------------------------------------- #
def render(glass, st, sc=SCENE2, cfg=None, device=DEV, moon_on=True):
    cfg = {**dict(shadow_samples=12, area_n=10, patch_nz=14, patch_nu=12,
                  shadow_div=2, gloss=True, bloom=True), **(cfg or {})}
    g = gbuffer(sc, glass, device)
    P, N, M, AO, D = g["P"], g["N"], g["M"], g["AO"], g["D"]
    Hp, Wp = P.shape[:2]
    sun_dir = torch.tensor(np.asarray(st["sun_dir"], np.float32), device=device)
    moon_dir = torch.tensor(np.asarray(st["moon_dir"], np.float32), device=device)
    sun_rgb = torch.tensor(np.asarray(st["sun_rgb"], np.float32), device=device)
    moon_rgb = torch.tensor(np.asarray(st["moon_rgb"], np.float32), device=device)
    sky_rgb = torch.tensor(np.asarray(st["sky_rgb"], np.float32), device=device)
    sunE, skyE = float(st["sun_E"]), float(st["sky_E"])
    moonE = float(st["moon_E"]) if moon_on else 0.0

    bodies = [(sun_dir, sunE, sun_rgb, sc.sun_angular_radius),
              (moon_dir, moonE, moon_rgb, sc.moon_angular_radius)]

    def direct(Pf, Nf, shadow=None):
        E = torch.zeros_like(Pf)
        beam = torch.zeros_like(Pf)
        for i, (d, Ei, rgb, ar) in enumerate(bodies):
            if Ei <= 0 or float(d[2]) >= 0:
                continue
            cosN = (Nf * d).sum(-1).clamp_min(0)
            if float(cosN.max()) <= 0:
                continue
            cone = math.hypot(ar, sc.glass_scatter_rad)
            T = beam_transmittance(Pf, d, sc, glass, cfg["shadow_samples"], cone)
            c = T * (Ei * (1 - sc.glass_diffuse_frac)) * rgb * cosN[..., None]
            if shadow is not None:
                c = c * shadow[i][..., None]
            E = E + c
            beam = beam + c
        ext = skyE * 0.5 * sky_rgb
        for d, Ei, rgb, _ in bodies:
            if Ei > 0 and float(d[2]) < 0:
                ext = ext + Ei * (-float(d[2])) * sc.glass_diffuse_frac * rgb
        E = E + window_area_light(Pf, Nf, sc, glass, ext, cfg["area_n"])
        return E, beam

    # --- architectural soft shadows, at reduced resolution ---
    dv = cfg["shadow_div"]
    Ps = P[::dv, ::dv].reshape(-1, 3)
    Ns = N[::dv, ::dv].reshape(-1, 3)
    shadows = []
    for d, Ei, _, _ in bodies:
        if Ei <= 0 or float(d[2]) >= 0:
            shadows.append(torch.ones(Hp, Wp, device=device))
            continue
        # stop each shadow ray at the window plane (see sdf2.soft_shadow)
        tw = (-Ps[..., 2] / d[2]).clamp(min=0.0) - 0.02
        s = sdf2.soft_shadow(Ps + Ns * 4e-3, d.expand_as(Ps), sc, tmax=tw)
        s = s.reshape(P[::dv, ::dv].shape[:2])
        shadows.append(torch.nn.functional.interpolate(
            s[None, None], size=(Hp, Wp), mode="bilinear", align_corners=False)[0, 0])

    Ed, beam = direct(P.reshape(-1, 3), N.reshape(-1, 3),
                      [s.reshape(-1) for s in shadows])
    Ed = Ed.reshape(Hp, Wp, 3)
    beam = beam.reshape(Hp, Wp, 3)

    # --- interreflection on the real nave surfaces ---
    Pp, Np, Ap, albp, FF = patch_system(sc, cfg["patch_nz"], cfg["patch_nu"], device)
    sh_p = []
    for d, Ei, _, _ in bodies:
        if Ei <= 0 or float(d[2]) >= 0:
            sh_p.append(torch.ones(Pp.shape[0], device=device))
        else:
            twp = (-Pp[..., 2] / d[2]).clamp(min=0.0) - 0.02
            sh_p.append(sdf2.soft_shadow(Pp + Np * 4e-3, d.expand_as(Pp), sc, tmax=twp))
    Ep, _ = direct(Pp, Np, sh_p)
    B = radiosity(Ep, albp, FF, sc.n_bounces)

    Ps2 = P[::dv, ::dv].reshape(-1, 3)
    Ns2 = N[::dv, ::dv].reshape(-1, 3)
    ind = torch.zeros_like(Ps2)
    for i in range(0, Pp.shape[0], 256):
        W = Pp[i:i + 256][None] - Ps2[:, None]
        r2 = (W * W).sum(-1).clamp_min(1e-4)
        wd = W / r2.sqrt()[..., None]
        ci = (wd * Ns2[:, None]).sum(-1).clamp_min(0)
        cj = (-wd * Np[i:i + 256][None]).sum(-1).clamp_min(0)
        ff = ci * cj / r2 * Ap[i:i + 256][None] / math.pi
        ind = ind + (ff[..., None] * B[i:i + 256][None]).sum(1)
    ind = ind.reshape(*P[::dv, ::dv].shape[:2], 3)
    ind = torch.nn.functional.interpolate(ind.permute(2, 0, 1)[None], size=(Hp, Wp),
                                          mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    ind = ind * AO[..., None]

    diffuse = g["albedo"] * (Ed + ind) / math.pi

    # --- the glass, shaded as a window onto the real sky ---
    ug, vg = g["ug"], g["vg"]
    tau = glass.sample(ug, vg, "tau")
    scat = glass.sample(ug, vg, "scatter")[..., 0] * sc.glass_scatter_gain
    Lext = sky_radiance(D, st, sc, moon_on)
    # the diffusing part of the glass sees the whole sky, not one direction
    ext_mean = skyE / math.pi * torch.tensor(np.asarray(st["sky_rgb"], np.float32),
                                             device=device)
    for d, Ei, rgb, _ in bodies:
        if Ei > 0 and float(d[2]) < 0:
            ext_mean = ext_mean + Ei * (-float(d[2])) / math.pi * rgb
    Lthrough = (1 - scat)[..., None] * Lext + scat[..., None] * ext_mean
    # rays that do not clear the reveal see lit stone instead of sky
    reveal_L = (ext_mean * 0.16)
    Lthrough = torch.where(g["exits"][..., None], Lthrough, reveal_L.expand_as(Lthrough))
    glass_rad = tau * Lthrough

    # Fresnel highlight on the inner face of the glass
    gn = glass.sample(ug, vg, "nrm")
    gn = gn / gn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cosv = (-(D * gn).sum(-1)).clamp(0, 1)
    F = 0.0426 + 0.9574 * (1 - cosv) ** 5
    room_L = (ind + Ed * 0.25).mean((0, 1)) / math.pi
    glass_rad = glass_rad * (1 - F)[..., None] + F[..., None] * room_L * sc.glass_spec

    radiance = torch.where(g["sees_glass"][..., None], glass_rad, diffuse)

    # --- floor specular: the window reflected in polished stone ---
    spec_pass = torch.zeros_like(radiance)
    if cfg["gloss"]:
        fm = (M.long() == 0)
        R = D.clone()
        R[..., 1] = -R[..., 1]
        okz = R[..., 2] < -1e-6
        tz = (0.0 - P[..., 2]) / R[..., 2].clamp(max=-1e-6)
        Q = P + tz[..., None] * R
        uu, vv = window_uv(Q, sc)
        cos_v = (-D[..., 1]).clamp(0, 1)
        a2 = sc.floor_gloss_alpha ** 2
        Fr = 0.04 + 0.96 * (1 - cos_v) ** 5
        Fr = Fr * (2 * cos_v / (cos_v + torch.sqrt(a2 + (1 - a2) * cos_v * cos_v)
                                ).clamp_min(1e-6)).clamp(0, 1)
        blur = sc.floor_gloss_rough * tz
        s = torch.zeros_like(radiance)
        wsum = 0.0
        for k in range(sc.floor_gloss_taps):
            rr = math.sqrt((k + 0.5) / sc.floor_gloss_taps)
            a = 2.399963 * k
            w = math.exp(-2.0 * rr * rr)
            s = s + w * glass.sample(
                uu + rr * math.cos(a) * blur / (sc.wx1 - sc.wx0),
                vv + rr * math.sin(a) * blur * sc.floor_gloss_aniso / (sc.wy1 - sc.wy0),
                "tau")
            wsum += w
        spec = (s / wsum) * ext_mean
        ks = (sc.floor_gloss * Fr)[..., None]
        m = fm & okz & (tz > 0)
        spec_pass = torch.where(m[..., None], spec * ks, torch.zeros_like(spec))
        radiance = torch.where(m[..., None], radiance * (1 - ks) + spec * ks, radiance)

    if cfg["bloom"]:
        radiance = bloom(radiance, sc)

    passes = {"direct": g["albedo"] * Ed / math.pi, "indirect": g["albedo"] * ind / math.pi,
              "specular": spec_pass, "glass": glass_rad * g["sees_glass"][..., None],
              "albedo": g["albedo"], "beam": beam, "ao": AO}
    return radiance, passes, g


# --------------------------------------------------------------------------- #
def render_time(glass, t_hours, mode="cinematic", sc=SCENE2, cfg=None,
                site=sunsky.SITE, moon_on=True):
    st = sunsky.state(float(t_hours), site)
    lin, passes, g = render(glass, st, sc, cfg, moon_on=moon_on)
    ev = float(sunsky.cinematic_ev(st)) if mode == "cinematic" else 0.0
    img = tonemap(lin, EXPOSURE_FIXED * (2.0 ** ev))
    meta = dict(t_hours=float(t_hours), exposure_mode=mode,
                exposure_fixed=EXPOSURE_FIXED, cinematic_ev_stops=round(ev, 3),
                sun_alt=round(float(st["sun_alt"]), 3), sun_az=round(float(st["sun_az"]), 3),
                moon_alt=round(float(st["moon_alt"]), 3),
                moon_az=round(float(st["moon_az"]), 3),
                sun_E=float(st["sun_E"]), moon_E=float(st["moon_E"]),
                sky_E=float(st["sky_E"]), dominant=str(st["dominant"]),
                mean_linear=float(lin.mean()))
    return img, lin, passes, meta


def to_png(img):
    return cv2.cvtColor((img.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8),
                        cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="rose_celestial")
    ap.add_argument("--times", nargs="+", type=float, default=[8.5, 13.0, 17.75, 1.0])
    ap.add_argument("--mode", default="cinematic", choices=["fixed", "cinematic"])
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--passes", action="store_true", help="also write the AOV passes")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sc = Scene2()
    sc.camera.width = a.width
    sc.camera.height = int(round(a.width * 9 / 16))
    glass = Glass2(a.design)
    out = a.out or os.path.join(ROOT, "outputs", "v2", "renders", a.design)
    os.makedirs(out, exist_ok=True)
    metas = []
    for t in a.times:
        t0 = time.time()
        img, lin, passes, meta = render_time(glass, t, a.mode, sc)
        meta["seconds"] = round(time.time() - t0, 2)
        meta["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        nm = f"t{t:05.2f}_{a.mode}".replace(".", "p")
        cv2.imwrite(os.path.join(out, nm + ".png"), to_png(img))
        if a.passes:
            ex = EXPOSURE_FIXED * (2.0 ** meta["cinematic_ev_stops"])
            for k, v in passes.items():
                if v.dim() == 2:
                    v = v[..., None].expand(-1, -1, 3)
                cv2.imwrite(os.path.join(out, f"{nm}_{k}.png"),
                            to_png(tonemap(v, ex if k not in ("albedo", "ao") else 1.0)))
        metas.append(meta)
        print(f"t={t:5.2f} {meta['dominant']:>4} EV={meta['cinematic_ev_stops']:5.2f} "
              f"mean={meta['mean_linear']:.5f} ({meta['seconds']}s)")
    with open(os.path.join(out, f"meta_{a.mode}.json"), "w") as f:
        json.dump({"scene": sc.as_dict(), "site": sunsky.SITE, "frames": metas}, f, indent=1)


if __name__ == "__main__":
    main()
