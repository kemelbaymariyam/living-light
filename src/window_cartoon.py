"""Living Light - Stage 1a: the structural window "cartoon".

In stained glass the *cartoon* is the full-size line drawing that fixes where
every lead line runs before a single piece of glass is cut. We author ours the
same way: this module produces an exact planar subdivision of a gothic lancet
window into individually identified glass cells, together with the opaque
lead / stone / saddle-bar mask.

Nothing here comes from a neural network, and that is the point. The glass
cells are *structurally known before generation*, so SDXL is asked only to
paint colour into a subdivision we already own. The lead-line geometry of the
final asset is therefore guaranteed to agree with the generated artwork
instead of being recovered by segmenting it afterwards.

Lead widths follow real glazing practice: a heavy came outlines the principal
figures, a lighter came divides the background field, iron saddle bars and
stone tracery are heavier still and fully opaque.

Outputs per design, in outputs/designs/<name>/ :
    cartoon_lead.png   hi-res opaque mask (lead + stone + bars), white on black
    guide.png          768x1152 white-on-black line guide for the ControlNet
    aperture.png       the window hole in the wall
    cells.npy          int32 cell-id map (0 = opaque), hi-res
    semantic.npy       uint8 semantic-region map
    cells.json         per-cell area / centroid / semantic identity
"""
import argparse
import json
import math
import os
import sys
import zlib

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdf2d as S

ASPECT = 1.5                        # window height / width
SPRING = ASPECT - math.sqrt(3) / 2  # gothic equilateral arch springing line
WINDOW_WIDTH_M = 2.4                # 1 uv unit = 2.4 m

SEM = {0: "sky", 1: "tree", 2: "leaf", 3: "rose_petal", 4: "rose_center",
       5: "border", 6: "halo", 7: "roundel", 8: "flower"}

# half-widths in window-UV units (1 uv = 2.4 m)
LEAD_THIN_HW = 0.0030   # field came,  ~7 mm
LEAD_BOLD_HW = 0.0052   # figure came, ~12 mm
BAR_HW = 0.0068         # iron saddle bar, ~16 mm
STONE_HW = 0.0150       # stone tracery, ~36 mm


# --------------------------------------------------------------------------- #
# lancet geometry
# --------------------------------------------------------------------------- #
def lancet_boundary_dist(X, Y):
    """Unsigned distance to the lancet outline (5 boundary curves)."""
    d = S.segment(X, Y, 0.0, 0.0, 1.0, 0.0)
    d = torch.minimum(d, S.segment(X, Y, 0.0, 0.0, 0.0, SPRING))
    d = torch.minimum(d, S.segment(X, Y, 1.0, 0.0, 1.0, SPRING))
    d = torch.minimum(d, S.arc(X, Y, 0.0, SPRING, 1.0, 0.0, math.pi / 3))
    d = torch.minimum(d, S.arc(X, Y, 1.0, SPRING, 1.0,
                               math.atan2(math.sqrt(3) / 2, -0.5), math.pi))
    return d


def lancet_inside(X, Y):
    rect = (X >= 0) & (X <= 1) & (Y >= 0) & (Y <= SPRING)
    d1 = torch.sqrt((X - 0.0) ** 2 + (Y - SPRING) ** 2)
    d2 = torch.sqrt((X - 1.0) ** 2 + (Y - SPRING) ** 2)
    return rect | ((Y > SPRING) & (d1 <= 1.0) & (d2 <= 1.0))


def inside_np(x, y):
    if 0 <= x <= 1 and 0 <= y <= SPRING:
        return True
    if y > SPRING:
        return (math.hypot(x, y - SPRING) <= 1.0) and (math.hypot(x - 1, y - SPRING) <= 1.0)
    return False


def lancet_bdist_np(x, y):
    """Scalar distance to the lancet outline (numpy/python side)."""
    def seg(ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy)))
        return math.hypot(x - (ax + vx * t), y - (ay + vy * t))

    def arcd(cx, cy, r, a0, a1):
        ang = math.atan2(y - cy, x - cx)
        if (ang - a0) % (2 * math.pi) <= (a1 - a0) % (2 * math.pi):
            return abs(math.hypot(x - cx, y - cy) - r)
        return min(math.hypot(x - cx - r * math.cos(a0), y - cy - r * math.sin(a0)),
                   math.hypot(x - cx - r * math.cos(a1), y - cy - r * math.sin(a1)))

    return min(seg(0, 0, 1, 0), seg(0, 0, 0, SPRING), seg(1, 0, 1, SPRING),
               arcd(0.0, SPRING, 1.0, 0.0, math.pi / 3),
               arcd(1.0, SPRING, 1.0, math.atan2(math.sqrt(3) / 2, -0.5), math.pi))


def boundary_ticks(step):
    """(point, inward-normal) pairs every ~`step` of arclength along the outline."""
    out = []
    n = max(2, int(round(1.0 / step)))
    for i in range(n):
        out.append((((i + 0.5) / n, 0.0), (0.0, 1.0)))
    n = max(2, int(round(SPRING / step)))
    for i in range(n):
        y = (i + 0.5) / n * SPRING
        out.append(((0.0, y), (1.0, 0.0)))
        out.append(((1.0, y), (-1.0, 0.0)))
    n = max(2, int(round((math.pi / 3) / step)))
    for i in range(n):
        a = (i + 0.5) / n * (math.pi / 3)
        p = (math.cos(a), SPRING + math.sin(a))
        out.append((p, (-math.cos(a), -math.sin(a))))
        out.append(((1.0 - p[0], p[1]), (math.cos(a), -math.sin(a))))
    return out


# --------------------------------------------------------------------------- #
# mosaic
# --------------------------------------------------------------------------- #
def poisson_seeds(rng, radius_fn, tries=30000):
    pts = []
    for _ in range(tries):
        x = rng.uniform(-0.03, 1.03)
        y = rng.uniform(-0.03, ASPECT + 0.03)
        r = radius_fn(x, y)
        if all((x - px) ** 2 + (y - py) ** 2 >= max(r, pr) ** 2 for px, py, pr in pts):
            pts.append((x, y, r))
    return np.array([[p[0], p[1]] for p in pts], dtype=np.float32)


def voronoi_edges(X, Y, seeds, half_width, chunk=96):
    """|second-nearest - nearest| small  ->  on a Voronoi edge."""
    d1 = torch.full_like(X, 1e9)
    d2 = torch.full_like(X, 1e9)
    sd = torch.as_tensor(seeds, device=X.device, dtype=X.dtype)
    for i in range(0, sd.shape[0], chunk):
        blk = sd[i:i + chunk]
        d = torch.sqrt((X[..., None] - blk[:, 0]) ** 2 + (Y[..., None] - blk[:, 1]) ** 2)
        two = torch.topk(torch.cat([d1[..., None], d2[..., None], d], -1),
                         2, dim=-1, largest=False).values
        d1, d2 = two[..., 0], two[..., 1]
    return (d2 - d1) < (2.0 * half_width)


# --------------------------------------------------------------------------- #
# tree
# --------------------------------------------------------------------------- #
def tree_skeleton(seed, keepout):
    """Recursive canopy that avoids `keepout(x, y)` and stays inside the lancet."""
    rng = np.random.RandomState(seed)
    segs, leaves, flowers = [], [], []
    MAXD = 4

    def ok(p):
        return (inside_np(p[0], p[1]) and not keepout(p[0], p[1])
                and lancet_bdist_np(p[0], p[1]) > 0.090)

    def grow(p, ang, length, rad, depth):
        q = (p[0] + length * math.cos(ang), p[1] + length * math.sin(ang))
        if not ok(q):                       # steer back towards the window axis
            for retry in (0.5, 1.0, -0.5):
                ang2 = ang + (retry if p[0] < 0.5 else -retry)
                q = (p[0] + length * 0.72 * math.cos(ang2),
                     p[1] + length * 0.72 * math.sin(ang2))
                if ok(q):
                    ang = ang2
                    break
            else:
                return
        r2 = rad * 0.56
        segs.append((p, q, rad, r2))
        if depth >= MAXD:
            for k in (-1, 1):               # one leaf pair per twig tip
                la = ang + k * 0.95 + rng.uniform(-0.2, 0.2)
                lp = (q[0] + 0.52 * length * math.cos(la),
                      q[1] + 0.52 * length * math.sin(la))
                if ok(lp) and lancet_bdist_np(*lp) > 0.105:
                    leaves.append((lp[0], lp[1], length * 0.80, length * 0.34, la))
            if rng.rand() < 0.30 and ok(q):
                flowers.append((q[0], q[1], length * 0.22))
            return
        spread = [0.52, 0.62, 0.74, 0.86][min(depth, 3)]
        for k in (-1, 1):
            na = max(0.22, min(math.pi - 0.22,
                               ang + k * spread * rng.uniform(0.82, 1.18)))
            grow(q, na, length * rng.uniform(0.70, 0.82), r2, depth + 1)
        if depth <= 2:                      # a leader shoot keeps the canopy full
            grow(q, ang + rng.uniform(-0.16, 0.16),
                 length * 0.66, r2 * 0.85, depth + 1)

    grow((0.5, -0.05), math.pi / 2, 0.46, 0.086, 1)
    for k in (-1, 1):                       # root flare
        segs.append(((0.5, 0.04), (0.5 + k * 0.20, -0.01), 0.046, 0.022))
    return segs, leaves, flowers


def cross_cuts(segs, every=0.075):
    """Perpendicular cuts so trunk and boughs are built from several glass pieces."""
    out = []
    for (a, b, r1, r2) in segs:
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = int(L / every)
        if n < 1:
            continue
        ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        for i in range(1, n + 1):
            t = i / (n + 1)
            cx, cy = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            r = r1 + (r2 - r1) * t
            sk = 0.35 * (1 if i % 2 else -1)          # alternate the cut angle
            px, py = -uy + sk * ux, ux + sk * uy
            nl = math.hypot(px, py)
            px, py = px / nl * r * 1.6, py / nl * r * 1.6
            out.append(((cx - px, cy - py), (cx + px, cy + py)))
    return out


# --------------------------------------------------------------------------- #
# designs
# --------------------------------------------------------------------------- #
def build_design(name, W, H, device="cuda"):
    xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) / W
    ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) / H * ASPECT
    X = xs[None, :].expand(H, W)
    Y = torch.flip(ys, [0])[:, None].expand(H, W)
    px = 1.0 / W
    thin_hw = max(LEAD_THIN_HW, 0.80 * px)
    bold_hw = max(LEAD_BOLD_HW, 1.20 * px)
    bar_hw = max(BAR_HW, 1.50 * px)
    stone_hw = max(STONE_HW, 2.00 * px)
    BIG = torch.full_like(X, 1e9)

    inside = lancet_inside(X, Y)
    bdist = lancet_boundary_dist(X, Y)
    thin, bold, stone = BIG.clone(), BIG.clone(), BIG.clone()
    sem = torch.zeros_like(X, dtype=torch.uint8)
    no_mosaic = torch.zeros_like(X, dtype=torch.bool)
    extra_opaque = torch.zeros_like(X, dtype=torch.bool)

    def A_thin(d):
        nonlocal thin
        thin = torch.minimum(thin, d)

    def A_bold(d):
        nonlocal bold
        bold = torch.minimum(bold, d)

    def A_stone(d):
        nonlocal stone
        stone = torch.minimum(stone, d)

    def paint(mask, sid, over=()):
        nonlocal sem
        cond = mask if not over else (mask & torch.isin(
            sem, torch.tensor(list(over), dtype=torch.uint8, device=device)))
        sem = torch.where(cond, torch.tensor(sid, dtype=torch.uint8, device=device), sem)

    # ---------------- shared: border band -------------------------------- #
    border_w = 0.060
    A_bold(torch.where(inside, (bdist - border_w).abs(), BIG))
    A_thin(torch.where(inside & (bdist < border_w), (bdist - border_w * 0.5).abs(), BIG))
    for (p, nv) in boundary_ticks(0.082):
        A_thin(S.segment(X, Y, p[0], p[1],
                         p[0] + nv[0] * border_w * 1.05, p[1] + nv[1] * border_w * 1.05))
    border = inside & (bdist < border_w)
    paint(border, 5)
    no_mosaic |= border
    field = inside & (bdist >= border_w)

    # ---------------- shared: iron saddle bars --------------------------- #
    bar_d = BIG.clone()
    for yb in (0.285, 0.615, 0.855, 1.345):
        bar_d = torch.minimum(bar_d, S.segment(X, Y, -0.1, yb, 1.1, yb))

    if name == "tree_celestial":
        rose_c, r_out, r_ring, r_pet, r_in = (0.5, 1.085), 0.268, 0.243, 0.231, 0.080
        keep = lambda x, y: math.hypot(x - rose_c[0], y - rose_c[1]) < r_out + 0.022

        # --- celestial oculus -------------------------------------------
        A_stone(S.circle(X, Y, *rose_c, r_out))
        A_bold(S.circle(X, Y, *rose_c, r_ring))
        A_bold(S.circle(X, Y, *rose_c, r_pet))
        A_bold(S.circle(X, Y, *rose_c, r_in))
        npet = 12
        for i in range(npet):
            a = i * 2 * math.pi / npet
            A_bold(S.segment(X, Y, rose_c[0] + r_in * math.cos(a), rose_c[1] + r_in * math.sin(a),
                             rose_c[0] + r_pet * math.cos(a), rose_c[1] + r_pet * math.sin(a)))
            b = (i + 0.5) * 2 * math.pi / npet
            rr = (r_in + r_pet) * 0.52
            A_thin(S.circle(X, Y, rose_c[0] + rr * math.cos(b), rose_c[1] + rr * math.sin(b),
                            (r_pet - r_in) * 0.30))
        rd = S.disk(X, Y, *rose_c, r_out)
        paint(rd < 0, 3)
        paint((rd < 0) & (S.disk(X, Y, *rose_c, r_pet) > 0), 6)
        paint(S.disk(X, Y, *rose_c, r_in) < 0, 4)
        no_mosaic |= rd < 0.004

        # --- the tree ----------------------------------------------------
        segs, leaves, flowers = tree_skeleton(11, keep)
        tsdf = BIG.clone()
        for (a, b, r1, r2) in segs:
            tsdf = torch.minimum(tsdf, S.round_cone(X, Y, a[0], a[1], b[0], b[1], r1, r2))
        tree_in = (tsdf < 0) & field
        A_bold(torch.where(field, tsdf.abs(), BIG))
        paint(tree_in & (sem == 0), 1)
        cut_d = BIG.clone()
        for (a, b) in cross_cuts(segs):
            cut_d = torch.minimum(cut_d, S.segment(X, Y, a[0], a[1], b[0], b[1]))
        extra_opaque |= (cut_d < thin_hw) & tree_in
        no_mosaic |= tsdf < 0.002

        for (lx, ly, ll, lw, la) in leaves:
            A_bold(S.leaf_outline(X, Y, lx, ly, ll, lw, la))
            lin = S.ellipse_disk(X, Y, lx, ly, ll * 0.5, lw * 0.5, la) < 0
            A_thin(torch.where(lin, S.segment(                      # midrib
                X, Y, lx - 0.42 * ll * math.cos(la), ly - 0.42 * ll * math.sin(la),
                lx + 0.42 * ll * math.cos(la), ly + 0.42 * ll * math.sin(la)), BIG))
            paint(lin, 2, over=(0, 1))
            no_mosaic |= S.leaf_outline(X, Y, lx, ly, ll, lw, la) < 0.004
            no_mosaic |= lin
        for (fx, fy, fr) in flowers:
            A_bold(S.circle(X, Y, fx, fy, fr))
            A_thin(S.circle(X, Y, fx, fy, fr * 0.42))
            fd = S.disk(X, Y, fx, fy, fr)
            paint((fd < 0) & (sem != 3) & (sem != 4), 8)
            no_mosaic |= fd < 0.004
        mos_r = lambda x, y: 0.082 if y < SPRING else 0.066

    elif name == "rose_celestial":
        sun_c = (0.5, 1.085)
        A_stone(S.circle(X, Y, *sun_c, 0.300))
        for r in (0.265, 0.155, 0.085):
            A_bold(S.circle(X, Y, *sun_c, r))
        for i in range(24):
            a = i * 2 * math.pi / 24
            A_bold(S.segment(X, Y, sun_c[0] + 0.155 * math.cos(a), sun_c[1] + 0.155 * math.sin(a),
                             sun_c[0] + 0.265 * math.cos(a), sun_c[1] + 0.265 * math.sin(a)))
        for i in range(12):
            a = (i + 0.5) * 2 * math.pi / 12
            A_bold(S.segment(X, Y, sun_c[0] + 0.085 * math.cos(a), sun_c[1] + 0.085 * math.sin(a),
                             sun_c[0] + 0.155 * math.cos(a), sun_c[1] + 0.155 * math.sin(a)))
        sd = S.disk(X, Y, *sun_c, 0.300)
        paint(sd < 0, 3)
        paint(S.disk(X, Y, *sun_c, 0.085) < 0, 4)
        no_mosaic |= sd < 0.004

        moon_c = (0.5, 0.40)
        A_stone(S.circle(X, Y, *moon_c, 0.200))
        A_bold(S.circle(X, Y, moon_c[0] + 0.090, moon_c[1], 0.180))
        md = S.disk(X, Y, *moon_c, 0.200)
        paint(md < 0, 4)
        no_mosaic |= md < 0.004

        for i in range(16):                               # star rays
            a = i * 2 * math.pi / 16 + 0.196
            A_bold(torch.where(field, S.segment(
                X, Y, sun_c[0] + 0.300 * math.cos(a), sun_c[1] + 0.300 * math.sin(a),
                sun_c[0] + 0.85 * math.cos(a), sun_c[1] + 0.85 * math.sin(a)), BIG))
        for rr in (0.44, 0.62):
            A_thin(torch.where(field & (sd > 0), S.circle(X, Y, *sun_c, rr), BIG))
        for (sx, sy) in [(0.14, 0.12), (0.86, 0.12), (0.17, 0.72), (0.83, 0.72),
                         (0.30, 0.04), (0.70, 0.04)]:
            pts = []
            for k in range(16):
                a = k * 2 * math.pi / 16 - math.pi / 2
                rr = 0.062 if k % 2 == 0 else 0.027
                pts.append((sx + rr * math.cos(a), sy + rr * math.sin(a)))
            A_bold(S.polyline(X, Y, pts, closed=True))
            paint(S.disk(X, Y, sx, sy, 0.030) < 0, 8)
            no_mosaic |= S.disk(X, Y, sx, sy, 0.068) < 0.004
        mos_r = lambda x, y: 0.090

    elif name == "botanical_lattice":
        A_stone(S.segment(X, Y, 0.5, 0.0, 0.5, SPRING + 0.04))
        for cx in (0.25, 0.75):
            A_stone(S.arc(X, Y, cx, 0.80, 0.20, 0.0, math.pi))
            A_bold(S.arc(X, Y, cx, 0.80, 0.142, 0.0, math.pi))
            A_bold(S.circle(X, Y, cx, 0.98, 0.058))
            no_mosaic |= S.disk(X, Y, cx, 0.98, 0.064) < 0.004
            paint(S.disk(X, Y, cx, 0.98, 0.058) < 0, 8)
        q = (0.5, 1.165)
        A_stone(S.circle(X, Y, *q, 0.215))
        for i in range(4):
            a = i * math.pi / 2 + math.pi / 4
            A_bold(S.circle(X, Y, q[0] + 0.102 * math.cos(a), q[1] + 0.102 * math.sin(a), 0.084))
        qd = S.disk(X, Y, *q, 0.215)
        paint(qd < 0, 3)
        no_mosaic |= qd < 0.004

        rng = np.random.RandomState(3)
        for sgn, x0 in ((1, 0.25), (-1, 0.75)):
            pts = [(x0 + sgn * 0.112 * math.sin(t / 25 * 3.1 * math.pi), t / 25 * 0.74)
                   for t in range(26)]
            vs = BIG.clone()
            for k in range(len(pts) - 1):
                a, b = pts[k], pts[k + 1]
                r1 = 0.030 * (1 - 0.62 * k / len(pts)) + 0.008
                r2 = 0.030 * (1 - 0.62 * (k + 1) / len(pts)) + 0.008
                vs = torch.minimum(vs, S.round_cone(X, Y, a[0], a[1], b[0], b[1], r1, r2))
            A_bold(torch.where(field, vs.abs(), BIG))
            paint((vs < 0) & field & (sem == 0), 1)
            no_mosaic |= vs < 0.002
            for k in range(2, len(pts) - 1, 3):
                a = math.atan2(pts[k + 1][1] - pts[k][1], pts[k + 1][0] - pts[k][0])
                for s2 in (-1, 1):
                    la = a + s2 * 1.15
                    lx = pts[k][0] + 0.070 * math.cos(la)
                    ly = pts[k][1] + 0.070 * math.sin(la)
                    A_bold(S.leaf_outline(X, Y, lx, ly, 0.125, 0.062, la))
                    lin = S.ellipse_disk(X, Y, lx, ly, 0.062, 0.031, la) < 0
                    paint(lin, 2, over=(0,))
                    no_mosaic |= S.leaf_outline(X, Y, lx, ly, 0.125, 0.062, la) < 0.004
                    no_mosaic |= lin
        mos_r = lambda x, y: 0.078
    else:
        raise ValueError(name)

    # ---------------- background mosaic ---------------------------------- #
    rng = np.random.RandomState(zlib.crc32(name.encode()) & 0x7FFFFFFF)
    seeds = poisson_seeds(rng, mos_r)
    mosaic = voronoi_edges(X, Y, seeds, thin_hw) & field & (~no_mosaic)

    opaque = ((thin < thin_hw) | (bold < bold_hw) | (bar_d < bar_hw)
              | (stone < stone_hw) | mosaic | extra_opaque) & inside

    out = {
        "opaque": opaque.cpu().numpy(),
        "inside": inside.cpu().numpy(),
        "semantic": sem.cpu().numpy(),
        "stone_only": (((bar_d < bar_hw) | (stone < stone_hw)) & inside).cpu().numpy(),
        "bold_only": ((bold < bold_hw) & inside).cpu().numpy(),
        "n_seeds": int(seeds.shape[0]),
    }
    del X, Y, thin, bold, stone, bar_d, sem, mosaic, BIG
    torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- #
def label_cells(opaque, inside, semantic, min_area=24):
    glass = (inside & ~opaque).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(glass, connectivity=4)
    remap = np.zeros(n, np.int32)
    keep, nid = [], 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            nid += 1
            remap[i] = nid
            keep.append(i)
    cells = remap[lab]
    meta = []
    for k, i in enumerate(keep, start=1):
        L, T, Wd, Ht = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                        stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        m = lab[T:T + Ht, L:L + Wd] == i
        sm = semantic[T:T + Ht, L:L + Wd][m]
        vals, cnts = np.unique(sm, return_counts=True)
        meta.append({"id": k, "area_px": int(stats[i, cv2.CC_STAT_AREA]),
                     "bbox": [int(L), int(T), int(Wd), int(Ht)],
                     "centroid_px": [float(cent[i][0]), float(cent[i][1])],
                     "semantic": SEM[int(vals[int(np.argmax(cnts))])]})
    return cells, meta, (glass > 0) & (cells == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="+",
                    default=["tree_celestial", "rose_celestial", "botanical_lattice"])
    ap.add_argument("--hi", type=int, default=1536)
    ap.add_argument("--guide-w", type=int, default=768)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = args.out or os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "outputs", "designs")

    for name in args.designs:
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=True)
        Wh, Hh = args.hi, int(round(args.hi * ASPECT))
        hi = build_design(name, Wh, Hh)
        cells, meta, dropped = label_cells(hi["opaque"], hi["inside"], hi["semantic"])
        opq = (hi["opaque"] | dropped) & hi["inside"]

        cv2.imwrite(os.path.join(d, "cartoon_lead.png"), (opq * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(d, "aperture.png"), (hi["inside"] * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(d, "stone.png"), (hi["stone_only"] * 255).astype(np.uint8))
        np.save(os.path.join(d, "cells.npy"), cells.astype(np.int32))
        np.save(os.path.join(d, "semantic.npy"), hi["semantic"])

        gw = args.guide_w
        g = build_design(name, gw, int(round(gw * ASPECT)))
        cv2.imwrite(os.path.join(d, "guide.png"), (g["opaque"] * 255).astype(np.uint8))

        areas = np.array([m["area_px"] for m in meta], float)
        scale = WINDOW_WIDTH_M / Wh
        info = {"design": name, "aspect": ASPECT, "springing_uv": SPRING,
                "window_width_m": WINDOW_WIDTH_M, "hi_res": [Wh, Hh],
                "guide_res": [gw, int(round(gw * ASPECT))],
                "lead_half_widths_uv": {"thin": LEAD_THIN_HW, "bold": LEAD_BOLD_HW,
                                        "bar": BAR_HW, "stone": STONE_HW},
                "n_cells": len(meta), "n_voronoi_seeds": hi["n_seeds"],
                "glass_fraction_of_aperture": float((cells > 0).sum() / hi["inside"].sum()),
                "opaque_fraction_of_aperture": float(opq.sum() / hi["inside"].sum()),
                "cell_area_px": {"min": float(areas.min()), "median": float(np.median(areas)),
                                 "mean": float(areas.mean()), "max": float(areas.max())},
                "median_cell_size_cm": float(np.sqrt(np.median(areas)) * scale * 100),
                "semantic_counts": {k: int(sum(1 for m in meta if m["semantic"] == k))
                                    for k in SEM.values()},
                "cells": meta}
        with open(os.path.join(d, "cells.json"), "w") as f:
            json.dump(info, f, indent=1)
        print(f"[{name}] cells={len(meta):5d} seeds={hi['n_seeds']:4d} "
              f"glass={info['glass_fraction_of_aperture']:.3f} "
              f"median={info['median_cell_size_cm']:.1f}cm "
              f"sem={ {k: v for k, v in info['semantic_counts'].items() if v} }")


if __name__ == "__main__":
    main()
