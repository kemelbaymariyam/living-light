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
import scene2                                         # noqa: E402
from glass_asset import srgb_to_linear               # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EXPOSURE_FIXED = 26.0        # chosen on rendered images: bright interior while the
                             # glass keeps its colour under the hue-preserving curve
LUM = torch.tensor([0.2126, 0.7152, 0.0722])


# --------------------------------------------------------------------------- #
class Glass2:
    """v2 glass: transmittance, surface normals, per-cell scatter."""

    def __init__(self, design, device=DEV, max_width=2048):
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

    def _level(self, src, u, v):
        H, W = src.shape[:2]
        x = (u * (W - 1)).clamp(0, W - 1)
        y = ((1 - v) * (H - 1)).clamp(0, H - 1)
        x0, y0 = x.floor().long(), y.floor().long()
        x1 = (x0 + 1).clamp(max=W - 1)
        y1 = (y0 + 1).clamp(max=H - 1)
        fx, fy = (x - x0.float())[..., None], (y - y0.float())[..., None]
        return (src[y0, x0] * (1 - fx) * (1 - fy) + src[y0, x1] * fx * (1 - fy)
                + src[y1, x0] * (1 - fx) * fy + src[y1, x1] * fx * fy)

    def _pyramid(self, what, src):
        """Mip levels (2x2 area averages). tau is premultiplied by coverage, so averaging it is correct."""
        key = "_mip_" + what
        if not hasattr(self, key):
            lv = [src]
            while min(lv[-1].shape[:2]) > 8 and len(lv) < 9:
                t = lv[-1].permute(2, 0, 1)[None]
                lv.append(torch.nn.functional.avg_pool2d(t, 2, ceil_mode=True)[0].permute(1, 2, 0))
            setattr(self, key, lv)
        return getattr(self, key)

    def sample_lod(self, u, v, what, lod):
        """Trilinear lookup for what the camera sees: lod = log2(texels per pixel). Without it a 2048-px window
        seen 200 px wide would be point-sampled and its lead lines would alias into stair-steps."""
        src = {"tau": self.tau, "open": self.open, "ap": self.ap[..., None],
               "nrm": self.nrm, "scatter": self.scatter[..., None]}[what]
        lv = self._pyramid(what, src)
        lod = lod.clamp(0, len(lv) - 1 - 1e-4)
        k0 = lod.floor().long()
        f = (lod - k0.float())[..., None]
        out = torch.zeros((*u.shape, src.shape[-1]), device=u.device)
        for k in range(len(lv) - 1):
            m = k0 == k
            if m.any():
                a = self._level(lv[k], u[m], v[m])
                b = self._level(lv[k + 1], u[m], v[m])
                out[m] = a * (1 - f[m]) + b * f[m]
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        return out * inside[..., None]

    def mean_tau(self):
        if not hasattr(self, "_mtau"):
            w = self.ap[..., None]
            self._mtau = (self.tau * w).sum((0, 1)) / w.sum().clamp_min(1)
        return self._mtau

    def sample(self, u, v, what="tau"):
        src = {"tau": self.tau, "open": self.open, "ap": self.ap[..., None],
               "nrm": self.nrm, "scatter": self.scatter[..., None]}[what]
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        return self._samp(src, u, v) * inside[..., None]


LEAD_ALB = (0.085, 0.085, 0.080)      # linear albedo of the lead came
BRONZE_ALB = (0.16, 0.11, 0.06)      # candlesticks
WAX_ALB = (0.78, 0.74, 0.64)         # candle wax
# a candle flame (~1850 K), normalised to unit luminance
CANDLE_RGB = torch.tensor([1.0, 0.50, 0.17]) / (0.2126 * 1.0 + 0.7152 * 0.50 + 0.0722 * 0.17)
CANDLE_SCHEDULE = ((16.75, 21.5),)   # evening prayer only (local time); out 21:30-22:15, then the moon


CANDLE_FADE_H = 0.75     # candles are put out over 45 minutes
CANDLE_FADE_STOPS = 12.0  # ... dimming 12 stops on a log curve with eased ends, so the exposure follows smoothly


def candles_on(t_hours):
    """0..1: the candles burn during morning and evening prayer and are out in the deep night, when the full
    moon has the chapel to itself (it shines through the glass 22:00-03:30 on 2026-02-01).

    Lighting is a step: the first flame is ~1000x the moonlit sky inside the room, so no ramp makes it look
    gradual (the 24 h film starts at 05:30 to put this step at its first frame). Putting them out is a
    logarithmic fade (12 stops in 45 min, eased at both ends) - a linear fade looks smooth until the last few percent, where the
    exposure jumps."""
    t = float(t_hours) % 24.0
    on = 0.0
    for a, b in CANDLE_SCHEDULE:
        if a <= t < b:
            on = max(on, 1.0)
        elif b <= t < b + CANDLE_FADE_H:
            x = (t - b) / CANDLE_FADE_H
            on = max(on, 2.0 ** (-CANDLE_FADE_STOPS * x * x * (3.0 - 2.0 * x)))
    return on


LAMP_RGB = torch.tensor([1.0, 0.10, 0.06]) / (0.2126 * 1.0 + 0.7152 * 0.10 + 0.0722 * 0.06)   # red glass


def candle_lights(sc, st, device):
    """[(position, rgb intensity in our units: E = I / r^2, kind)] of every flame that is lit: the step candles and
    the pilaster sconces follow the prayer schedule, the red sanctuary lamp burns day and night.
    1 cd = 1 lux at 1 m = 1e-5."""
    on = candles_on(st["t"])
    t = float(st["t"])
    out = []
    for k, (pos, cd, kind) in enumerate(sdf2.light_points(sc)):
        if kind == "lamp":
            out.append((torch.tensor(pos, device=device), LAMP_RGB.to(device) * cd * 1e-5, kind))
            continue
        if on <= 0:
            continue
        # a slight, slow flicker: 2-4 cycles per hour of day = 2-4 Hz in the 24 s film. (The old 977/433 rad per hour
        # aliased to random frame-to-frame jitter.)
        flick = 1.0 + 0.05 * math.sin(2 * math.pi * 2.3 * t + 1.7 * k) * math.sin(2 * math.pi * 3.7 * t + k)
        out.append((torch.tensor(pos, device=device), CANDLE_RGB.to(device) * cd * 1e-5 * on * flick, kind))
    return out


EV_MAX = 21.0     # the original capped the artistic exposure at +16 EV. Before dawn the moon has left the south window and
                  # only moonlit sky reaches the glass (0.01-0.02 lx); the camera needs up to +21 EV there (06:30, moon setting, sun not up), or the room goes black.


def cinematic_ev(st, sc=None):
    """sunsky.cinematic_ev, metering the candles too: a lit candle is ~1000x the full moon inside the room, and
    the camera (like the eye) adapts to it. Candle flux is expressed as the window illuminance that would put
    the same flux into the room through the glass (mean transmittance ~0.5)."""
    e = float(sunsky.window_incidence(st))
    if sc is not None:
        on = candles_on(st["t"])
        a_win = sc.win_w * (sc.win_h - sc.win_w / 2) + 0.5 * math.pi * (sc.win_w / 2) ** 2
        flux = sum(cd * (1.0 if kind == "lamp" else on) for _, cd, kind in sdf2.light_points(sc))
        e += 4 * math.pi * flux * 1e-5 / (0.5 * a_win)
    ev = sunsky.CINEMATIC_GAMMA * math.log2(sunsky.E_NOON_REFERENCE / max(e, 1e-9))
    return float(min(max(ev, 0.0), EV_MAX))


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
    # texture footprint per pixel -> mip level, and the lead's coverage of each pixel (0 lead .. 1 glass)
    gy_u, gx_u = torch.gradient(ug * glass.W)
    gy_v, gx_v = torch.gradient(vg * glass.H)
    foot = torch.maximum((gx_u ** 2 + gx_v ** 2).sqrt(), (gy_u ** 2 + gy_v ** 2).sqrt())
    lod = torch.log2(foot.clamp_min(1.0)) - 1.0           # one level sharper than the footprint (GPU-style bias)
    cov = glass.sample_lod(ug, vg, "open", lod)[..., 0]
    cover = in_ap & (t_glass < t_arch)
    open_here = cov > 0.35
    sees_glass = cover & open_here
    sees_lead = cover & (~open_here)

    t = torch.where(sees_glass | sees_lead, t_glass, t_arch)
    P = E + t[..., None] * D
    N = sdf2.normal(P, sc)
    N = torch.where((sees_glass | sees_lead)[..., None],
                    torch.tensor([0.0, 0.0, 1.0], device=device).expand_as(N), N)
    M = sdf2.material(P, N, sc)
    M = torch.where(cover, torch.full_like(M, 3.0), M)
    AO = sdf2.ao(P, N, sc)
    AO = torch.where(sees_glass | sees_lead, torch.ones_like(AO), AO)

    # does a ray crossing the glass clear the outer face of the reveal?
    Qo = E + ((-sc.wall_thickness - E[2]) / D[..., 2].clamp(max=-1e-6))[..., None] * D
    uo, vo = window_uv(Qo, sc)
    exits = (glass.sample(uo, vo, "ap")[..., 0] > 0.5) & cover

    alb = torch.zeros_like(P)
    for mid, c in ((0, sc.albedo_floor), (1, sc.albedo_wall), (2, sc.albedo_vault),
                   (3, sc.albedo_stone), (4, sc.albedo_stone), (5, BRONZE_ALB), (6, WAX_ALB),
                   (7, sc.albedo_stone), (8, (0.45, 0.25, 0.08))):
        m = M.long() == mid
        if m.any():
            alb[m] = torch.tensor(c, dtype=torch.float32, device=device)
    # SDXL-painted chapel (KAIST version): floor flagstones, ashlar walls, a starry fresco on the vault
    if _CHAPEL_TEX.get("on", True):
        _apply_chapel_textures(alb, P, M, sc, device, N)
    # flagstones and ashlar courses (only where no painted texture is used)
    fm = (M.long() == 0) & torch.tensor(not _CHAPEL_TEX.get("on", True), device=device)
    if fm.any():
        gx = torch.remainder(P[..., 0][fm] / 0.78, 1.0)
        gz = torch.remainder(P[..., 2][fm] / 0.78, 1.0)
        joint = ((gx < 0.030) | (gx > 0.970) | (gz < 0.030) | (gz > 0.970)).float()
        mot = 0.90 + 0.10 * torch.sin(P[..., 0][fm] * 3.1) * torch.cos(P[..., 2][fm] * 2.3)
        alb[fm] = alb[fm] * (mot * (1 - 0.42 * joint))[..., None]
    wm = ((M.long() == 1) | (M.long() == 2)) & torch.tensor(not _CHAPEL_TEX.get("on", True), device=device)
    if wm.any():
        band = torch.remainder(P[..., 1][wm] / 0.58, 1.0)
        line = ((band < 0.028) | (band > 0.972)).float()
        alb[wm] = alb[wm] * (1.0 - 0.14 * line)[..., None]

    # lead came: dark weathered lead, not the stone it used to borrow its albedo from
    alb = torch.where(cover[..., None], torch.tensor(LEAD_ALB, device=device).expand_as(alb), alb)
    out = dict(D=D, t=t, P=P, N=N, M=M, AO=AO, albedo=alb, eye=E,
               sees_glass=sees_glass, sees_lead=sees_lead, exits=exits,
               ug=ug, vg=vg, cover=cover, cov=cov, lod=lod)
    _CACHE[key] = out
    return out



# ---------------- SDXL-painted chapel textures (KAIST version) ----------------
# fresco  one painted strip that runs round all four walls below the springing (circular, no seam)
# vault   the starry ceiling fresco, also on the two lunettes above the springing
# floor   limestone flags seen from above
# stone   smooth dressed limestone for the carved frame, pilasters, string course and step; the joints between
#         its blocks (voussoirs round the arch, courses up the jambs) are drawn here, not painted
_CHAPEL_TEX = {"on": True}
CARPET_HW = 0.62        # half width of the runner (m)
CARPET_LEN = 4.6        # metres of runner one carpet texture covers (mirrored beyond)
_TEXK = {"fresco": 1.0, "floor": 1.1026, "vault": 2.3428, "stone": 1.0}
STONE_M = 1.2                               # metres of stone per stone texture tile


def _tex_path(name):
    """assets/chapel/<variant>/tex_<name>.jpg for the current chapel setting, else the shared painting."""
    v = _CHAPEL_TEX.get("variant", "a")
    pv = os.path.join(ROOT, "assets", "chapel", v, f"tex_{name}.jpg")
    return pv if v != "a" and os.path.exists(pv) else os.path.join(ROOT, "assets", "chapel", f"tex_{name}.jpg")


def _tex(name, device):
    path = _tex_path(name)
    key = "t_" + path
    if key not in _CHAPEL_TEX:
        im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        if name == "stone":                 # no mip-maps here: pre-filter the fine grain so it does not alias
            im = cv2.GaussianBlur(im, (0, 0), 2.0)
        t = torch.tensor(srgb_to_linear(im), dtype=torch.float32, device=device)
        _CHAPEL_TEX[key] = t
    return _CHAPEL_TEX[key]


def _load_gains():
    p = os.path.join(ROOT, "assets", "chapel", "tex_gain.json")
    if os.path.exists(p):
        _TEXK.update(json.load(open(p)))
    v = _CHAPEL_TEX.get("variant", "a")
    pv = os.path.join(ROOT, "assets", "chapel", v, "tex_gain.json")
    if v != "a" and os.path.exists(pv):
        _TEXK.update(json.load(open(pv)))


def _sample_tex(t, u, v):
    """Bilinear lookup, u right, v down (image rows), both in [0, 1]."""
    H, W = t.shape[:2]
    g = torch.stack([u * 2 - 1, v * 2 - 1], -1).view(1, 1, -1, 2)
    out = torch.nn.functional.grid_sample(t.permute(2, 0, 1)[None], g, mode="bilinear", padding_mode="border",
                                          align_corners=False)
    return out[0, :, 0].T


def _mirror(t):                             # mirrored repeat: no seam where a texture tiles
    t = torch.remainder(t, 2.0)
    return torch.where(t <= 1, t, 2 - t)


def _hash1(k):
    return torch.frac(torch.sin(k * 12.9898 + 4.1) * 43758.5453)


def _joint(q, w):
    """1 on a joint line: q in block units, w = half the line width in the same units."""
    f = (q - torch.floor(q + 0.5)).abs()
    return (1 - ((f - w) / (w * 0.8)).clamp(0, 1))


def window_contour(x, y, sc):
    """Position along the opening's outline (m): up the left jamb, round the arch, down the right jamb."""
    a_ = sc.win_w * 0.5
    sp_ = sc.wy0 + sc.win_h - a_
    hj = sp_ - sc.wy0
    th = torch.atan2(y - sp_, x - sc.win_cx)
    return torch.where(y > sp_, hj + a_ * (math.pi - th),
                       torch.where(x < sc.win_cx, y - sc.wy0, hj + a_ * math.pi + (sp_ - y)))


def stone_blocks(x, y, z, sc, kind):
    """(block id, joint 0..1, u, v) for the dressed stone. kind: 0 frame, 1 pilaster, 2 string, 3 step, 4 reveal"""
    a_ = sc.win_w * 0.5
    sp_ = sc.wy0 + sc.win_h - a_
    hj = sp_ - sc.wy0
    jw = 0.0065                                            # half joint width (m)
    if kind == 0:
        c = window_contour(x, y, sc)
        lw = sdf2.lancet2d(x, y, sc)
        th = torch.atan2(y - sp_, x - sc.win_cx)
        nv = 9                                             # voussoirs round the arch (odd: a keystone on top)
        qa = (math.pi - th) / (math.pi / nv)
        ra = (a_ + lw.clamp(min=0)) * math.pi / nv         # voussoir length at this radius (m)
        nj = 8                                             # courses up each jamb
        qj = torch.where(x < sc.win_cx, (y - sc.wy0) / (hj / nj), (y - sc.wy0) / (hj / nj) + 50)
        arch = y > sp_
        blk = torch.where(arch, torch.floor(qa) + 100, torch.floor(qj))
        jt = torch.where(arch, _joint(qa, jw / ra), _joint(qj, jw / (hj / nj)))
        jt = torch.where(y < sc.wy0 - 0.01, torch.zeros_like(jt), jt)    # the sill is one long stone
        blk = torch.where(y < sc.wy0 - 0.01, torch.full_like(blk, 200.0), blk)
        u, v = c / STONE_M, (lw + z) / STONE_M
    elif kind == 1:
        q = y / (sc.springing / 6)
        blk, jt = torch.floor(q) + 7 * torch.round(z), _joint(q, jw / (sc.springing / 6))
        u, v = (z + x.abs()) / STONE_M, y / STONE_M
    elif kind == 2:
        q = z / 0.8
        blk, jt = torch.floor(q) + 300 + 50 * (x > 0), _joint(q, jw / 0.8)
        u, v = (z + x.abs()) / STONE_M, (y + x.abs()) / STONE_M
    elif kind == 3:
        q = x / 0.8
        blk, jt = torch.floor(q) + 400, _joint(q, jw / 0.8)
        u, v = x / STONE_M, y / STONE_M
    else:
        blk, jt = torch.full_like(x, 500.0), torch.zeros_like(x)
        u, v = window_contour(x, y, sc) / STONE_M, -z / STONE_M
    return blk, jt, _mirror(u + 0.37 * kind), _mirror(v)


def _apply_detail_textures(alb, P, M, N, sc, device):
    """SDXL-painted furnishings: bronze for all metal, the altar's crimson frontal, linen top and stone sides."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    m = M.long()
    me = m == 5
    if me.any() and _has_tex("bronze"):
        u = _mirror((x[me] + z[me]) * 1.6)
        v = _mirror(y[me] * 1.6 + x[me] * 0.3)
        alb[me] = _sample_tex(_tex("bronze", device), u, v) * _TEXK.get("bronze", 1.0)
    al = m == 7
    if al.any():
        xs, ys, zs = x[al], y[al], z[al]
        n = N[al]
        out = alb[al].clone()
        w, d = sc.altar_w, sc.altar_d
        yb, yt = sc.step_h, sc.step_h + sc.altar_h - 0.06
        front = (n[:, 2] > 0.6) & (ys < yt + 0.002)
        top = n[:, 1] > 0.6
        if front.any() and _has_tex("altar_frontal"):
            u = ((xs[front] + w / 2) / w).clamp(0, 1)
            v = ((yt - ys[front]) / (yt - yb)).clamp(0, 1)
            out[front] = _sample_tex(_tex("altar_frontal", device), u, v) * _TEXK.get("altar_frontal", 1.0)
        if top.any() and _has_tex("altar_linen"):
            u = ((xs[top] + w / 2 + 0.04) / (w + 0.08)).clamp(0, 1)
            v = ((zs[top] - (sc.altar_z - d / 2 - 0.04)) / (d + 0.08)).clamp(0, 1)
            out[top] = _sample_tex(_tex("altar_linen", device), u, v) * _TEXK.get("altar_linen", 1.0)
        rest = ~(front | top)
        if rest.any() and _has_tex("stone"):
            u, v = _mirror((xs[rest] + zs[rest]) / STONE_M), _mirror(ys[rest] / STONE_M)
            out[rest] = _sample_tex(_tex("stone", device), u, v) * _TEXK["stone"]
        alb[al] = out


def _has_tex(name):
    return os.path.exists(_tex_path(name))


def _apply_chapel_textures(alb, P, M, sc, device, N=None):
    _CHAPEL_TEX["variant"] = getattr(sc, "variant", "a")
    _load_gains()
    hw, dep, ys, apex = sc.half_width, sc.depth, sc.springing, sc.apex
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    m = M.long()
    f = m == 0
    if f.any():
        alb[f] = _sample_tex(_tex("floor", device), ((x[f] + hw) / (2 * hw)).clamp(0, 1),
                             (z[f] / dep).clamp(0, 1)) * _TEXK["floor"]
        if getattr(sc, "carpet", False) and _has_tex("carpet"):   # a runner down the nave to the step
            c = f & (x.abs() < CARPET_HW) & (z > sc.step_depth + 0.05) & (z < dep - 0.4)
            if c.any():
                u = ((x[c] + CARPET_HW) / (2 * CARPET_HW)).clamp(0, 1)
                v = _mirror((z[c] - sc.step_depth - 0.05) / CARPET_LEN)
                alb[c] = _sample_tex(_tex("carpet", device), u, v) * _TEXK.get("carpet", 1.0)
    end_all = (z < 0.15) | (z > dep - 0.15)
    w = m == 1                               # the four walls below the springing: one fresco strip all round
    if w.any():
        xs, zs = x[w], z[w]
        per = 2 * dep + 4 * hw
        s_ = torch.where(zs < 0.15, 2 * dep + 2 * hw + (hw - xs),
             torch.where(zs > dep - 0.15, dep + (xs + hw),
             torch.where(xs < 0, zs + (-xs - hw).clamp(min=0), dep + 2 * hw + (dep - zs) + (xs - hw).clamp(min=0))))
        u = torch.remainder(s_ / per, 1.0)
        v = (1 - y[w] / ys).clamp(0, 1)
        alb[w] = _sample_tex(_tex("fresco", device), u, v) * _TEXK["fresco"]
    lu = (m == 2) & end_all                  # lunettes: the starry sky carries on down to the springing
    if lu.any():
        back = z[lu] > dep * 0.5
        u = torch.where(back, (x[lu] + hw) / dep, 0.42 + (x[lu] + hw) / dep).clamp(0, 1)
        v = torch.where(back, 0.55 + (apex - y[lu]) / 9.8, 0.02 + (apex - y[lu]) / 9.8).clamp(0, 1)
        alb[lu] = (_sample_tex(_tex("vault", device), u, v) * _TEXK["vault"]).clamp(0, 0.95)
    vt = (m == 2) & ~end_all
    if vt.any():
        # along the vault's curve (arc length springing -> apex), not across the width
        aR = math.atan2(apex - ys, sc.arc_c)
        sv = (torch.atan2(y[vt] - ys, x[vt].abs() + sc.arc_c) / aR).clamp(0, 1)
        tv = torch.where(x[vt] >= 0, 1 - 0.5 * sv, 0.5 * sv)
        alb[vt] = (_sample_tex(_tex("vault", device), (z[vt] / dep).clamp(0, 1), tv) *
                   _TEXK["vault"]).clamp(0, 0.95)
    st = (m == 3) | (m == 4)                 # dressed stone
    if st.any():
        xs, ys_, zs = x[st], y[st], z[st]
        if getattr(sc, "frame", False):
            on_frame = (sdf2.frame_sdf(xs, ys_, zs, sc) < 0.006) & (zs > -0.01)
        else:
            on_frame = (zs < sc.surround_d + 0.02) & (sdf2.lancet2d(xs, ys_, sc) < sc.surround_w + 0.03)
        string = (ys_ - sc.string_y).abs() < sc.string_h * 0.5 + 0.03
        step = ((zs - sc.step_depth).abs() < 0.05) & (ys_ < sc.step_h + 0.02)
        kind = torch.where(m[st] == 4, 4, torch.where(on_frame, 0, torch.where(step, 3, torch.where(string, 2, 1))))
        out = torch.zeros((xs.shape[0], 3), device=device)
        for k in range(5):
            kk = kind == k
            if not kk.any():
                continue
            blk, jt, u, v = stone_blocks(xs[kk], ys_[kk], zs[kk], sc, k)
            tint = 0.93 + 0.14 * _hash1(blk)
            c = _sample_tex(_tex("stone", device), u.clamp(0, 1), v.clamp(0, 1)) * _TEXK["stone"]
            out[kk] = c * (tint * (1 - 0.55 * jt))[..., None]
        alb[st] = out
    if N is not None:
        _apply_detail_textures(alb, P, M, N, sc, device)


def _aces(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0, 1)


_NIGHT_TINT = torch.tensor([0.50, 0.72, 1.35]) / (0.2126 * 0.50 + 0.7152 * 0.72 + 0.0722 * 1.35)   # moonlit blue


def scotopic(x, night):
    """Night vision (Purkinje shift). In the dark the eye switches to the rods: most sensitive to blue-green,
    colour-blind, so moonlight looks blue-white although it is slightly redder than sunlight. Rod luminance from
    CIE XYZ (V' approximation 0.36169 Z + 1.18214 Y - 0.36633 X), shown blue-white; bright pixels (the window)
    stay on the cones and keep their colour."""
    if night <= 0:
        return x
    X = x @ torch.tensor([0.4124, 0.3576, 0.1805], device=x.device)
    Y = x @ torch.tensor([0.2126, 0.7152, 0.0722], device=x.device)
    Z = x @ torch.tensor([0.0193, 0.1192, 0.9505], device=x.device)
    Ys = (0.36169 * Z + 1.18214 * Y - 0.36633 * X).clamp_min(0)
    w = night * (1 - ((Y - 0.03) / (0.30 - 0.03)).clamp(0, 1)) ** 2
    return x * (1 - w[..., None]) + (Ys[..., None] * _NIGHT_TINT.to(x.device)) * w[..., None]


def tonemap(lin, exposure, desat_start=0.80, night=0.0):
    """Hue-preserving filmic tone map.

    Applying ACES per channel is what made the glass go pale as soon as the
    exposure was raised enough to show the room: once two channels saturate,
    the cell loses its colour. Here the curve is applied to *luminance* and the
    chromaticity is carried through unchanged, with a deliberate desaturation
    confined to the top of the range so that only genuinely over-bright things
    - the solar disc - burn out to white.
    """
    x = scotopic((lin * exposure).clamp_min(0), night)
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
    cands = candle_lights(sc, st, device)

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
        # candles: point lights, inverse square, with their own soft shadows (shadow[2 + k])
        for k, (pc, Irgb, _kind) in enumerate(cands):
            v = pc - Pf
            r2 = (v * v).sum(-1).clamp_min(0.04)                 # no hot spot closer than 20 cm
            cosN = (Nf * v).sum(-1).clamp_min(0) / r2.sqrt()
            c = Irgb * (cosN / r2)[..., None]
            if shadow is not None and len(shadow) > 2 + k:
                c = c * shadow[2 + k][..., None]
            E = E + c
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

    for pc, _, _kind in cands:
        v = pc - Ps
        dist = v.norm(dim=-1).clamp_min(1e-3)
        # start clear of the surface and keep the penumbra tight: a flame a few dm from a wall is seen at grazing
        # angles, where the soft-shadow estimate printed stair-stepped rings
        s = sdf2.soft_shadow(Ps + Ns * 0.03, v / dist[..., None], sc, k=28.0, tmin=0.08,
                             tmax=(dist - 0.06).clamp(min=0.0))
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
    for pc, _, _kind in cands:
        v = pc - Pp
        dist = v.norm(dim=-1).clamp_min(1e-3)
        sh_p.append(sdf2.soft_shadow(Pp + Np * 0.03, v / dist[..., None], sc, k=28.0, tmin=0.08,
                                     tmax=(dist - 0.06).clamp(min=0.0)))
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
        # disc form factor A / (pi r^2 + A): the plain 1 / r^2 kernel blows up for pixels a few cm from a patch
        # centre (pilaster sides next to the wall patches) and printed a row of bright dots there
        ff = ci * cj * Ap[i:i + 256][None] / (math.pi * r2 + Ap[i:i + 256][None])
        ind = ind + (ff[..., None] * B[i:i + 256][None]).sum(1)
    ind = ind.reshape(*P[::dv, ::dv].shape[:2], 3)
    ind = torch.nn.functional.interpolate(ind.permute(2, 0, 1)[None], size=(Hp, Wp),
                                          mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    ind = ind * AO[..., None]

    diffuse = g["albedo"] * (Ed + ind) / math.pi

    # --- the glass, shaded as a window onto the real sky ---
    ug, vg = g["ug"], g["vg"]
    lod, cov, cover = g["lod"], g["cov"], g["cover"]
    tau = glass.sample_lod(ug, vg, "tau", lod)                       # premultiplied by glass coverage
    scat = glass.sample_lod(ug, vg, "scatter", lod)[..., 0] * sc.glass_scatter_gain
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
    gn = glass.sample_lod(ug, vg, "nrm", lod)
    gn = gn / gn.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cosv = (-(D * gn).sum(-1)).clamp(0, 1)
    F = 0.0426 + 0.9574 * (1 - cosv) ** 5
    room_L = (ind + Ed * 0.25).mean((0, 1)) / math.pi
    glass_rad = glass_rad * (1 - F)[..., None] + (F * cov)[..., None] * room_L * sc.glass_spec

    # each window pixel is part glass, part lead: blend by the lead's coverage, so came edges are smooth
    radiance = torch.where(cover[..., None], glass_rad + (1 - cov)[..., None] * diffuse, diffuse)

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

    shafts = torch.zeros_like(radiance)
    if cfg.get("shafts", True):
        ext_g = skyE * 0.5 * sky_rgb
        for d_, Ei_, rgb_, _ in bodies:
            if Ei_ > 0 and float(d_[2]) < 0:
                ext_g = ext_g + Ei_ * (-float(d_[2])) * sc.glass_diffuse_frac * rgb_
        shafts = light_shafts(g, bodies, sc, glass, st, cfg.get("shaft_steps", 64), cands=cands, ext=ext_g)
        radiance = radiance + shafts
    radiance = radiance + candle_flame_sprites(g, cands, sc, st)
    if getattr(sc, "votives", False) and candles_on(st["t"]) > 0:   # votive cups glow amber around the flame
        Lc = CANDLE_RGB.to(device) * (candles_on(st["t"]) * 0.15 * sc.votive_cd * 1e-5 / (math.pi * 0.028 ** 2))
        radiance = torch.where((M.long() == 8)[..., None], radiance + Lc, radiance)
    if getattr(sc, "lamp", False):                             # the red glass cup of the sanctuary lamp glows
        # the flame seen through thick red glass: ~20 % of its luminance spread over the cup
        Lg = LAMP_RGB.to(device) * (0.2 * sc.lamp_cd * 1e-5 / (math.pi * 0.065 ** 2))
        radiance = torch.where((M.long() == 8)[..., None], radiance + Lg, radiance)

    if cfg["bloom"]:
        radiance = bloom(radiance, sc)

    passes = {"shafts": shafts, "direct": g["albedo"] * Ed / math.pi, "indirect": g["albedo"] * ind / math.pi,
              "specular": spec_pass, "glass": glass_rad * cover[..., None],
              "albedo": g["albedo"], "beam": beam, "ao": AO}
    return radiance, passes, g


# --------------------------------------------------------------------------- #
# light shafts: the beam of the sun (or moon) through the glass, made visible by the chapel's dusty air
# --------------------------------------------------------------------------- #
HAZE = float(os.environ.get("LL_HAZE", 0.026))  # dust in the chapel air (1/m), the same at every hour
SMOKE = float(os.environ.get("LL_SMOKE", 0.16))  # candle smoke added at its fullest (1/m): night ~12x the dust
BEAM_SPREAD = 0.02      # rad: the glass scatters each beam a little, so shaft edges soften with distance
# Scene choice, not optics: the chapel's candles are lit in the late afternoon as the sun sinks below ~24 deg,
# burn through the night and are put out in the morning once the sun is ~24 deg up again (about 10:00 in February). Their smoke is what makes
# the low golden beams of dawn and dusk and the moonbeam at night visible; by day only dust remains and the rays
# show where the light comes toward the viewer (midday).
HAZE_G = float(os.environ.get("LL_HAZE_G", 0.45))          # Henyey-Greenstein asymmetry: dust scatters mostly forward, so looking toward the
                        # window the shafts glow, seen from the side they fade


def _smooth(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def candle_smoke(st):
    """0..1: candles burning (sun below -2 deg) fading out as the sun climbs to 24 deg (and back at dusk)."""
    return 1.0 - _smooth(-2.0, 24.0, float(st["sun_alt"]))


def haze_k(i, st):
    """Scattering coefficient of the air (1/m) for light i (0 sun, 1 moon): dust + candle smoke."""
    return HAZE + SMOKE * candle_smoke(st)


def night_weight(st):
    """How far vision has gone over to the rods: 0 by day, 0.9 once the sun is 12 deg below the horizon."""
    return 0.9 * _smooth(-2.0, -12.0, float(st["sun_alt"]))


def glow_cells(glass, sc, nu=4, nv=8):
    """The window as an area source: centre, glass area and mean transmittance of a nu x nv grid of patches."""
    key = ("glow", nu, nv, sc.win_w, sc.win_h)
    if key not in _CACHE:
        H, W = glass.H, glass.W
        hh, ww = H // nv, W // nu
        tau = glass.tau[:hh * nv, :ww * nu].reshape(nv, hh, nu, ww, 3)
        ap = glass.ap[:hh * nv, :ww * nu].reshape(nv, hh, nu, ww)
        frac = ap.mean((1, 3))                                            # (nv, nu) aperture fraction
        col = (tau * ap[..., None]).sum((1, 3)) / ap.sum((1, 3)).clamp_min(1)[..., None]
        iv, iu = torch.meshgrid(torch.arange(nv, device=glass.tau.device), torch.arange(nu, device=glass.tau.device),
                                indexing="ij")
        u = (iu.float() + 0.5) / nu
        v = 1 - (iv.float() + 0.5) / nv                                  # texture rows run top -> bottom
        pos = torch.stack([sc.wx0 + u * (sc.wx1 - sc.wx0), sc.wy0 + v * (sc.wy1 - sc.wy0), torch.zeros_like(u)], -1)
        area = frac * (sc.wx1 - sc.wx0) * (sc.wy1 - sc.wy0) / (nu * nv)
        keep = frac.reshape(-1) > 0.02
        _CACHE[key] = (pos.reshape(-1, 3)[keep], area.reshape(-1)[keep], col.reshape(-1, 3)[keep])
    return _CACHE[key]


def flame_list(cands, sc, st):
    """[(position, strength)] of every visible flame; strength 1 = a 1.5 cd church candle."""
    out = []
    for pc, Irgb, kind in cands:
        if kind == "candle":
            out.append((pc, float((Irgb.sum() / (CANDLE_RGB.sum() * 1.5e-5)).clamp(0, 2))))
    on = candles_on(st["t"])
    if getattr(sc, "votives", False) and on > 0:
        dev = cands[0][0].device if cands else DEV
        out += [(torch.tensor(p_, device=dev), on * sc.votive_cd / 1.5) for p_ in sdf2.votive_flames(sc)]
    return out


def candle_flame_sprites(g, cands, sc, st):
    """The flames themselves: a small teardrop of ~12000 cd/m2, widened to at least a pixel so it never aliases."""
    if not cands:
        return torch.zeros_like(g["D"])
    E, D, t = g["eye"], g["D"], g["t"]
    Hp, Wp = t.shape
    pix = 2 * math.tan(math.radians(sc.camera.fov_h_deg) / 2) / Wp        # radians per pixel
    out = torch.zeros_like(D)
    for pc, on in flame_list(cands, sc, st):
        size = max(on, 0.05) ** 0.5                      # smaller candles, smaller flames
        ts = ((pc - E) * D).sum(-1)
        q = E + ts[..., None] * D - pc
        dist = (pc - E).norm()
        w = torch.tensor(pix * float(dist), device=D.device) * 0.7
        rx = float(torch.sqrt(torch.tensor((0.0065 * size) ** 2) + w.cpu() ** 2))
        ry_up = float(torch.sqrt(torch.tensor((0.020 * size) ** 2) + w.cpu() ** 2))
        ry_dn = float(torch.sqrt(torch.tensor((0.008 * size) ** 2) + w.cpu() ** 2))
        dy = q[..., 1]
        dxz = (q[..., 0] ** 2 + q[..., 2] ** 2).sqrt()
        ry = torch.where(dy > 0, torch.full_like(dy, ry_up), torch.full_like(dy, ry_dn))
        e = torch.exp(-((dxz / rx) ** 2 + (dy / ry) ** 2) * 2.0) * (0.0065 * 0.020 * size * size) / (rx * ry_up)
        vis = ((ts > 0) & (ts < t + 0.02)).float()
        L = 0.12 * min(on / size / size, 2.0)                             # 12000 cd/m2 in our units
        core = torch.tensor([1.0, 0.86, 0.62], device=D.device)
        out = out + (e * vis * L)[..., None] * core
    return out


_NOISE_C = {}


def _noise_consts(device):
    if device not in _NOISE_C:
        o = torch.tensor([[dx, dy, dz] for dz in (0.0, 1.0) for dy in (0.0, 1.0) for dx in (0.0, 1.0)],
                         device=device)                                    # the 8 lattice corners
        _NOISE_C[device] = (o, torch.tensor([127.1, 311.7, 74.7], device=device))
    return _NOISE_C[device]


def _vnoise(p):
    """Value noise in [0, 1]: hashed integer lattice, smoothstep weights, all 8 corners at once (as shader.js)."""
    o, hv = _noise_consts(p.device)
    i = torch.floor(p)
    f = p - i
    w = f * f * (3 - 2 * f)
    h = torch.remainder(torch.sin(((i[..., None, :] + o) * hv).sum(-1)) * 43758.5453, 1.0)      # (..., 8)
    ww = torch.where(o.bool(), w[..., None, :], 1 - w[..., None, :]).prod(-1)                   # (..., 8)
    return (h * ww).sum(-1)


SMOKE_MEAN = 1.065      # mean of exp(4 (n - 0.5)) over the room, so the density averages 1


def smoke_density(X, st):
    """Uneven air: wisps of smoke and dust (two octaves of value noise, ~0.9 m and ~0.45 m), drifting slowly up
    through the day. Mean 1, roughly 0.3 to 2.5: multiplies the haze, so rays break up instead of being even
    bars."""
    t = float(st["t"])
    q = X / 0.9 + X.new_tensor([0.13 * t, -0.35 * t, 0.07 * t])
    n = 0.62 * _vnoise(q) + 0.38 * _vnoise(q * 2.03 + 17.0)
    return torch.exp(3.0 * (n - 0.5)) / SMOKE_MEAN


def light_shafts(g, bodies, sc, glass, st, steps=40, cands=(), ext=None):
    """Single scattering marched along each camera ray up to the first surface (or the glass).

    At every step the beam reaching that point is the light that crossed the glass at z = 0 (tau there) and
    cleared the outer face of the reveal - the same test as the light pools on the floor, so each coloured
    pane draws its own coloured shaft. Steps are jittered per pixel and the result lightly blurred.
    """
    E, D, t = g["eye"], g["D"], g["t"]
    Hp, Wp = t.shape
    dev = D.device
    out = torch.zeros(Hp, Wp, 3, device=dev)
    tmax = t.clamp(max=20.0)
    yy, xx = torch.meshgrid(torch.arange(Hp, device=dev, dtype=torch.float32),
                            torch.arange(Wp, device=dev, dtype=torch.float32), indexing="ij")
    jit = torch.remainder(torch.sin(xx * 12.9898 + yy * 78.233) * 43758.5453, 1.0)   # white noise, as GLSL fract
    G = HAZE_G
    # the smoke pattern is smooth: evaluate it at 1/4 resolution and interpolate
    Dq, tq, jq = D[::4, ::4], tmax[::4, ::4], jit[::4, ::4]
    up = lambda a: torch.nn.functional.interpolate(a[None, None], size=(Hp, Wp), mode="bilinear",
                                                   align_corners=False)[0, 0]
    dens = [up(smoke_density(E + ((k + jq) * (tq / steps))[..., None] * Dq, st)) for k in range(steps)]
    for i, (d, Ei, rgb, ar) in enumerate(bodies):
        if Ei <= 0 or float(d[2]) >= -1e-4:
            continue
        cos = (D * d).sum(-1)
        ph = (1 - G * G) / (4 * math.pi * (1 + G * G - 2 * G * cos).clamp_min(1e-6) ** 1.5)
        acc = torch.zeros(Hp, Wp, 3, device=dev)
        dt = tmax / steps
        tmp = torch.tensor([0.0, 1.0, 0.0], device=dev) if abs(float(d[1])) < 0.9 else torch.tensor([1.0, 0.0, 0.0], device=dev)
        t1 = torch.cross(d, tmp, dim=-1); t1 = t1 / t1.norm()
        t2 = torch.cross(d, t1, dim=-1)
        for k in range(steps):
            X = E + ((k + jit) * dt)[..., None] * D
            # each step looks back along a slightly different direction inside the beam's spread: the same,
            # evenly spread set for every pixel (per-pixel random directions sparkled as grain)
            u1 = (k * 0.618034 + 0.31) % 1.0
            u2 = (k * 0.754877 + 0.17) % 1.0
            rr = BEAM_SPREAD * math.sqrt(u1)
            dk = d + t1 * (rr * math.cos(6.2831853 * u2)) + t2 * (rr * math.sin(6.2831853 * u2))
            dk = (dk / dk.norm()).expand_as(X)
            si = -X[..., 2] / dk[..., 2]
            Qi = X + si[..., None] * dk
            Qo = X + ((-sc.wall_thickness - X[..., 2]) / dk[..., 2])[..., None] * dk
            ui, vi = window_uv(Qi, sc)
            uo, vo = window_uv(Qo, sc)
            # a blurred level of the glass (as the viewer): full detail made neighbouring pixels sparkle
            T = glass.sample_lod(ui, vi, "tau", torch.full_like(ui, 3.5)) * glass.sample(uo, vo, "ap") \
                * (si > 0)[..., None]
            acc = acc + T * (dt * dens[k])[..., None]
        out = out + acc * (Ei * (1 - sc.glass_diffuse_frac)) * rgb * (haze_k(i, st) * ph)[..., None]
    sig = haze_k(0, st)
    # candle halo: each flame lights the smoke around it (inverse square, the same phase function)
    if cands:
        dt = tmax / steps
        for k in range(steps):
            X = E + ((k + jit) * dt)[..., None] * D
            for pc, Irgb, _kind in cands:
                v = pc - X
                r2 = (v * v).sum(-1).clamp_min(4e-4)
                c = (D * v).sum(-1) / r2.sqrt()
                ph = (1 - G * G) / (4 * math.pi * (1 + G * G - 2 * G * c).clamp_min(1e-6) ** 1.5)
                out = out + (sig * ph / r2 * dt * dens[k])[..., None] * Irgb
    # the glass's diffused light (and the skylight it passes) leaves the window in every direction: its glow in
    # the air, from a 4 x 8 grid of window patches, each with its own colour, computed at half resolution
    if ext is not None and float(ext.max()) > 0:
        pos, area, col = glow_cells(glass, sc)
        Lw = ext[None] * col / math.pi                                     # (n, 3) radiance of each patch
        h2, w2 = (Hp + 1) // 2, (Wp + 1) // 2
        D2 = D[::2, ::2]
        t2 = tmax[::2, ::2]
        j2 = jit[::2, ::2]
        acc = torch.zeros(h2, w2, 3, device=dev)
        n2 = max(8, steps // 3)
        dt2 = t2 / n2
        for k in range(n2):
            X = E + ((k + j2) * dt2)[..., None] * D2                        # (h2, w2, 3)
            v = pos[None, None] - X[..., None, :]                          # (h2, w2, n, 3) toward each patch
            r2 = (v * v).sum(-1)
            r = r2.sqrt().clamp_min(1e-3)
            cosw = (-v[..., 2] / r).clamp_min(0)
            om = area[None, None] * cosw / torch.maximum(r2, area[None, None])
            c = (D2[..., None, :] * v).sum(-1) / r
            ph = (1 - G * G) / (4 * math.pi * (1 + G * G - 2 * G * c).clamp_min(1e-6) ** 1.5)
            acc = acc + ((om * ph)[..., None] * Lw[None, None]).sum(-2) * (sig * dt2 * smoke_density(X, st))[..., None]
        acc = torch.nn.functional.interpolate(acc.permute(2, 0, 1)[None], size=(Hp, Wp), mode="bilinear",
                                              align_corners=False)[0].permute(1, 2, 0)
        out = out + acc
    out = torch.nn.functional.avg_pool2d(out.permute(2, 0, 1)[None], 3, 1, 1, count_include_pad=False)[0]
    return out.permute(1, 2, 0)


# --------------------------------------------------------------------------- #
def render_time(glass, t_hours, mode="cinematic", sc=SCENE2, cfg=None,
                site=sunsky.SITE, moon_on=True):
    st = sunsky.state(float(t_hours), site)
    lin, passes, g = render(glass, st, sc, cfg, moon_on=moon_on)
    ev = cinematic_ev(st, sc) if mode == "cinematic" else 0.0
    img = tonemap(lin, EXPOSURE_FIXED * (2.0 ** ev), night=night_weight(st))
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
    sc = scene2.for_design(a.design)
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
