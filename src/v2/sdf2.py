"""Living Light v2 - the chapel as a signed distance field (torch).

`air(p)` is negative inside the space you can walk through and positive inside
stone. A camera ray is sphere-traced with step = -air(p).

The same CSG is mirrored in GLSL for the viewer; viewer and renderer are
checked against each other by comparing depth buffers (see verify2.py).

Material ids: 0 floor, 1 wall, 2 vault, 3 stone detail (pilaster / string /
surround / step), 4 window reveal.
"""
import math

import torch


def _box2(px, py, hx, hy):
    dx = px.abs() - hx
    dy = py.abs() - hy
    return (torch.clamp(dx, min=0) ** 2 + torch.clamp(dy, min=0) ** 2).sqrt() \
        + torch.clamp(torch.maximum(dx, dy), max=0)


def _box3(p, c, h):
    d = (p - c).abs() - h
    return (torch.clamp(d, min=0) ** 2).sum(-1).sqrt() \
        + torch.clamp(d.max(-1).values, max=0)


def _seg(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L = vx * vx + vy * vy
    t = (((px - ax) * vx + (py - ay) * vy) / L).clamp(0, 1)
    return ((px - (ax + vx * t)) ** 2 + (py - (ay + vy * t)) ** 2).sqrt()


def _arc(px, py, cx, cy, r, a0, a1):
    """Exact distance to a circular arc from a0 to a1 (radians, CCW)."""
    dx, dy = px - cx, py - cy
    rad = (dx * dx + dy * dy).sqrt()
    ang = torch.atan2(dy, dx)
    span = (a1 - a0) % (2 * math.pi)
    delta = (ang - a0) % (2 * math.pi)
    on = delta <= span
    e0 = ((px - (cx + r * math.cos(a0))) ** 2 + (py - (cy + r * math.sin(a0))) ** 2).sqrt()
    e1 = ((px - (cx + r * math.cos(a1))) ** 2 + (py - (cy + r * math.sin(a1))) ** 2).sqrt()
    return torch.where(on, (rad - r).abs(), torch.minimum(e0, e1))


def lancet2d(x, y, sc):
    """Signed distance to the window opening in its own plane (<0 inside).

    Distance to the boundary curves plus an inside test, rather than a
    min/max CSG of a rectangle and an arch: the CSG form collapses to zero
    along the springing line, which makes a sphere tracer stop dead there.
    """
    a = sc.win_w * 0.5
    cx, y0, h = sc.win_cx, sc.wy0, sc.win_h
    if getattr(sc, "win_shape", "lancet") == "round":         # round arch: semicircle of radius a on the jambs
        sp = y0 + h - a
        d = _seg(x, y, cx - a, y0, cx + a, y0)
        d = torch.minimum(d, _seg(x, y, cx - a, y0, cx - a, sp))
        d = torch.minimum(d, _seg(x, y, cx + a, y0, cx + a, sp))
        d = torch.minimum(d, _arc(x, y, cx, sp, a, 0.0, math.pi))
        rc = ((x - cx) ** 2 + (y - sp) ** 2).sqrt()
        inside = ((x - cx).abs() <= a) & (y >= y0) & ((y <= sp) | (rc <= a))
        return torch.where(inside, -d, d)
    sp = y0 + h * (1.0 - math.sqrt(3) / 2 / 1.5)
    R = 2 * a
    d = _seg(x, y, cx - a, y0, cx + a, y0)
    d = torch.minimum(d, _seg(x, y, cx - a, y0, cx - a, sp))
    d = torch.minimum(d, _seg(x, y, cx + a, y0, cx + a, sp))
    d = torch.minimum(d, _arc(x, y, cx - a, sp, R, 0.0, math.pi / 3))
    d = torch.minimum(d, _arc(x, y, cx + a, sp, R,
                              math.atan2(math.sqrt(3) / 2, -0.5), math.pi))
    rL = ((x - (cx - a)) ** 2 + (y - sp) ** 2).sqrt()
    rR = ((x - (cx + a)) ** 2 + (y - sp) ** 2).sqrt()
    inside = ((x - cx).abs() <= a) & (y >= y0) & ((y <= sp) | ((rL <= R) & (rR <= R)))
    return torch.where(inside, -d, d)


def _rbox2(px, py, bx, by, r):
    qx = px.abs() - bx + r
    qy = py.abs() - by + r
    return (torch.clamp(qx, min=0) ** 2 + torch.clamp(qy, min=0) ** 2).sqrt() \
        + torch.clamp(torch.maximum(qx, qy), max=0) - r


def frame_sdf(x, y, z, sc, lw=None):
    """The carved window frame, solid > 0 outside: a profile swept round the opening's outline.

    In the profile plane s = signed distance from the opening's edge (lancet2d, exact), t = z (out into the
    room): a band of width frame_w with rounded edges standing frame_d proud, a roll moulding on its inner edge
    and a hood moulding over the arch that stops just below the springing of the window head.
    """
    s = (lancet2d(x, y, sc) if lw is None else lw) + getattr(sc, "frame_rebate", 0.0)
    t = z
    band = _rbox2(s - sc.frame_w * 0.5, t - (sc.frame_d - 0.05) * 0.5, sc.frame_w * 0.5,
                  (sc.frame_d + 0.05) * 0.5, sc.frame_round)
    roll = ((s - sc.roll_s) ** 2 + (t - sc.frame_d) ** 2).sqrt() - sc.roll_r
    sp = sc.wy0 + sc.win_h - sc.win_w * 0.5
    hood = torch.maximum(((s - sc.hood_s) ** 2 + t ** 2).sqrt() - sc.hood_r, (sp - 0.05) - y)
    return torch.minimum(torch.minimum(band, roll), hood)


def _ccyl(x, y, z, cx, cz, r, y0, y1):
    """Vertical capped cylinder (axis at cx, cz; y0..y1)."""
    dr = ((x - cx) ** 2 + (z - cz) ** 2).sqrt() - r
    dy = torch.maximum(y0 - y, y - y1)
    return (torch.clamp(dr, min=0) ** 2 + torch.clamp(dy, min=0) ** 2).sqrt() + torch.clamp(
        torch.maximum(dr, dy), max=0)


def candle_parts(x, y, z, sc):
    """(candlestick, wax) solid distances for the two candlesticks on the step (> 0 outside)."""
    y0 = sc.step_h
    stick = torch.full_like(x, 1e9)
    wax = torch.full_like(x, 1e9)
    for sx in (-1.0, 1.0):
        cx, cz = sx * sc.candle_x, sc.candle_z
        d = _ccyl(x, y, z, cx, cz, 0.11, y0, y0 + 0.045) - 0.006                    # foot
        d = torch.minimum(d, _ccyl(x, y, z, cx, cz, 0.020, y0, y0 + 0.90))          # stem
        d = torch.minimum(d, ((x - cx) ** 2 + (y - (y0 + 0.46)) ** 2 + (z - cz) ** 2).sqrt() - 0.045)  # knop
        d = torch.minimum(d, ((x - cx) ** 2 + (y - (y0 + 0.16)) ** 2 + (z - cz) ** 2).sqrt() - 0.032)
        d = torch.minimum(d, _ccyl(x, y, z, cx, cz, 0.075, y0 + 0.885, y0 + 0.905) - 0.004)  # drip pan
        stick = torch.minimum(stick, d)
        wax = torch.minimum(wax, _ccyl(x, y, z, cx, cz, 0.032, y0 + 0.905, y0 + 1.18) - 0.003)
    return stick, wax


def sconce_spots(sc):
    """(x on the pilaster face, z) of every pilaster sconce; the arm points into the nave."""
    out = []
    for i in range(sc.n_pilasters):
        zc = sc.pilaster_first_z + i * sc.pilaster_spacing
        for sx in (-1.0, 1.0):
            out.append((sx, sx * (sc.half_width - sc.pilaster_d), zc))
    return out


_DETAIL = {}


def _detail_consts(sc, device, dtype):
    key = (id(sc), sc.n_pilasters, sc.sconce_y, sc.altar_w, sc.altar_z, str(device), dtype)
    if key not in _DETAIL:
        T = lambda v: torch.tensor(v, device=device, dtype=dtype).reshape(-1, 3)
        pc, ph, ac, ah = [], [], [], []
        for sx, fx, zc in sconce_spots(sc):
            yp = sc.sconce_y
            pc.append([fx - sx * 0.006, yp - 0.06, zc]); ph.append([0.008, 0.09, 0.05])      # back plate
            pc.append([fx - sx * 0.15, yp - 0.03, zc]); ph.append([0.15, 0.008, 0.008])      # arm
        yb = sc.step_h
        ac.append([0.0, yb + (sc.altar_h - 0.06) / 2, sc.altar_z])
        ah.append([sc.altar_w / 2, (sc.altar_h - 0.06) / 2, sc.altar_d / 2])                # body
        ac.append([0.0, yb + sc.altar_h - 0.03, sc.altar_z])
        ah.append([sc.altar_w / 2 + 0.04, 0.03, sc.altar_d / 2 + 0.04])                     # mensa (top slab)
        _DETAIL[key] = (T(pc), T(ph), T(ac), T(ah))
    return _DETAIL[key]


def detail_parts(x, y, z, sc):
    """(metal, wax, altar, lamp glass) solid distances of the church furnishings (> 0 outside)."""
    big = torch.full_like(x, 1e9)
    metal, wax, altar, lamp = big, big, big, big
    pc, ph, ac, ah = _detail_consts(sc, x.device, x.dtype)
    p = torch.stack([x, y, z], -1)
    if getattr(sc, "sconces", False):
        metal = _box3(p[..., None, :], pc, ph).min(-1).values
        for sx, fx, zc in sconce_spots(sc):
            cx = fx - sx * 0.30                                  # the pan stands 30 cm out from the pilaster
            yp = sc.sconce_y
            metal = torch.minimum(metal, _ccyl(x, y, z, cx, zc, 0.055, yp - 0.01, yp + 0.005) - 0.003)
            wax = torch.minimum(wax, _ccyl(x, y, z, cx, zc, 0.022, yp + 0.005, yp + 0.20) - 0.002)
    if getattr(sc, "altar", False):
        altar = _box3(p[..., None, :], ac, ah).min(-1).values - 0.004
    if getattr(sc, "votives", False):
        for x0, z0 in votive_stands(sc):
            for sx in (-1.0, 1.0):                                 # side frames
                metal = torch.minimum(metal, _box3(p, p.new_tensor([x0 + sx * 0.35, 0.55, z0]),
                                                   p.new_tensor([0.012, 0.55, 0.20])))
        for x, y, z in votive_tiers(sc):
            metal = torch.minimum(metal, _box3(p, p.new_tensor([x, y - 0.015, z]), p.new_tensor([0.35, 0.015, 0.07])))
            for dx in (-0.26, -0.13, 0.0, 0.13, 0.26):
                lamp = torch.minimum(lamp, _ccyl(p[..., 0], p[..., 1], p[..., 2], x + dx, z, 0.028, y, y + 0.06) - 0.002)
    if getattr(sc, "lamp", False):
        lx, ly, lz = sc.lamp_pos
        cup = ((x - lx) ** 2 + (y - ly) ** 2 + (z - lz) ** 2).sqrt() - 0.065
        lamp = torch.maximum(cup, (y - (ly + 0.035)))           # an open-topped glass cup
        rim = _ccyl(x, y, z, lx, lz, 0.075, ly + 0.03, ly + 0.045) - 0.003
        chain = _ccyl(x, y, z, lx, lz, 0.006, ly + 0.04, 6.30)
        metal = torch.minimum(metal, torch.minimum(rim, chain))
    return metal, wax, altar, lamp


def votive_stands(sc):
    """[(x, z)] of the two votive stands (setting b)."""
    return [(sx * sc.votive_x, sc.votive_z) for sx in (-1.0, 1.0)]


def votive_tiers(sc):
    """[(x, tier top y, z)] of the stands' three stepped tiers (front tier lowest)."""
    return [(x, 0.78 + 0.16 * k, z + 0.14 - 0.14 * k) for x, z in votive_stands(sc) for k in range(3)]


def votive_flames(sc):
    """Flame positions of the small candles: five cups on every tier."""
    return [(x + dx, y + 0.075, z) for x, y, z in votive_tiers(sc) for dx in (-0.26, -0.13, 0.0, 0.13, 0.26)]


def light_points(sc):
    """[(position, cd, kind)] of every flame: step candles, pilaster sconces ('candle') and the lamp ('lamp')."""
    out = []
    if getattr(sc, "candles", False):
        out += [(p, sc.candle_cd, "candle") for p in candle_flames(sc)]
    if getattr(sc, "sconces", False):
        for sx, fx, zc in sconce_spots(sc):
            out.append(((fx - sx * 0.30, sc.sconce_y + 0.23, zc), sc.sconce_cd, "candle"))
    if getattr(sc, "lamp", False):
        out.append((tuple(sc.lamp_pos), sc.lamp_cd, "lamp"))
    if getattr(sc, "votives", False):                          # each tier's five candles lumped into one light
        out += [((x, y + 0.08, z), 5 * sc.votive_cd, "votive") for x, y, z in votive_tiers(sc)]
    return out


def candle_flames(sc):
    """World positions of the flames (centre of the bright core)."""
    return [(sx * sc.candle_x, sc.step_h + 1.215, sc.candle_z) for sx in (-1.0, 1.0)]


_BOXES = {}


def _boxes(sc, device, dtype):
    """Centres and half sizes of the niches (air) and of the pilasters, string courses and step (solid). Built once
    per scene: creating them as small tensors on every call cost ~20 host-to-device copies per SDF evaluation."""
    key = (id(sc), sc.n_pilasters, sc.pilaster_first_z, sc.pilaster_spacing, sc.half_width, sc.depth, str(device), dtype)
    if key not in _BOXES:
        nc, nh, cs, hs = [], [], [], []
        for i in range(sc.n_pilasters + 1):
            zc = sc.pilaster_first_z + (i - 0.5) * sc.pilaster_spacing
            if zc < 0.6 or zc > sc.depth - 0.6:
                continue
            for sx in (-1.0, 1.0):
                nc.append([sx * (sc.half_width + sc.niche_d * 0.5), sc.niche_y0 + sc.niche_h * 0.5, zc])
                nh.append([sc.niche_d * 0.5 + 0.02, sc.niche_h * 0.5, sc.niche_w * 0.5])
        for i in range(sc.n_pilasters):
            zc = sc.pilaster_first_z + i * sc.pilaster_spacing
            for sx in (-1.0, 1.0):
                cs.append([sx * (sc.half_width - sc.pilaster_d * 0.5), sc.springing * 0.5, zc])
                hs.append([sc.pilaster_d * 0.5 + 0.02, sc.springing * 0.5, sc.pilaster_w * 0.5])
        for sx in (-1.0, 1.0):
            cs.append([sx * (sc.half_width - sc.string_d * 0.5), sc.string_y, sc.depth * 0.5])
            hs.append([sc.string_d * 0.5 + 0.02, sc.string_h * 0.5, sc.depth * 0.5])
        cs.append([0.0, sc.step_h * 0.5, sc.step_depth * 0.5])
        hs.append([sc.half_width, sc.step_h * 0.5, sc.step_depth * 0.5])
        T = lambda v: torch.tensor(v, device=device, dtype=dtype).reshape(-1, 3)
        _BOXES[key] = (T(nc), T(nh), T(cs), T(hs))
    return _BOXES[key]


def vault2d(x, y, sc):
    """Signed distance to the nave cross-section (<0 inside the air)."""
    a, ys, R, c = sc.half_width, sc.springing, sc.arc_R, sc.arc_c
    apex = sc.apex
    aR = math.atan2(apex - ys, c)          # apex angle on the right-hand arc
    d = _seg(x, y, -a, 0.0, a, 0.0)
    d = torch.minimum(d, _seg(x, y, -a, 0.0, -a, ys))
    d = torch.minimum(d, _seg(x, y, a, 0.0, a, ys))
    d = torch.minimum(d, _arc(x, y, -c, ys, R, 0.0, aR))                 # right half
    d = torch.minimum(d, _arc(x, y, c, ys, R, math.pi - aR, math.pi))    # left half
    rR = ((x + c) ** 2 + (y - ys) ** 2).sqrt()
    rL = ((x - c) ** 2 + (y - ys) ** 2).sqrt()
    inside = (x.abs() <= a) & (y >= 0) & ((y <= ys) | ((rR <= R) & (rL <= R)))
    return torch.where(inside, -d, d)


def air(p, sc, with_id=False):
    """Signed distance to the chapel's air volume. Negative inside."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]

    # --- the nave ---
    nave = torch.maximum(vault2d(x, y, sc), torch.maximum(-z, z - sc.depth))
    d = nave
    mid = torch.zeros_like(x)          # material id of the nearest air boundary

    # --- the window opening, straight through the wall ---
    wt = sc.wall_thickness
    # the aperture slab deliberately overlaps the nave. If it merely *touched*
    # the wall plane at z = 0 both SDFs would be zero there and a sphere tracer
    # would stop on the seam, sealing the window.
    ap = torch.maximum(lancet2d(x, y, sc), torch.maximum(-(z + wt), z - 0.6))
    d = torch.minimum(d, ap)

    # --- moulded surround: a shallow wider recess around the opening (original flat version) ---
    if not getattr(sc, "frame", False):
        sur = torch.maximum(lancet2d(x, y, sc) - sc.surround_w,
                            torch.maximum(-(z + 0.02), z - sc.surround_d))
        d = torch.minimum(d, sur)

    # --- blind arcade: recessed niches between the pilasters (all boxes at once, constants cached) ---
    nc, nh, sc_c, sc_h = _boxes(sc, p.device, p.dtype)
    if nc.shape[0]:
        d = torch.minimum(d, _box3(p[..., None, :], nc, nh).min(-1).values)
    # --- solids that eat into the air: pilasters, string courses, sanctuary step ---
    solid = _box3(p[..., None, :], sc_c, sc_h).min(-1).values
    # carved stone frame round the window, standing proud of the wall
    if getattr(sc, "frame", False):
        solid = torch.minimum(solid, frame_sdf(x, y, z, sc))
    if getattr(sc, "candles", False):
        st_, wx_ = candle_parts(x, y, z, sc)
        solid = torch.minimum(solid, torch.minimum(st_, wx_))
    if any(getattr(sc, k, False) for k in ("sconces", "altar", "lamp", "votives")):
        for part in detail_parts(x, y, z, sc):
            solid = torch.minimum(solid, part)
    d = torch.maximum(d, -solid)

    if not with_id:
        return d
    return d, mid


def normal(p, sc, eps=2.5e-3):
    """Gradient of `air` by central differences."""
    o = torch.zeros(3, device=p.device, dtype=p.dtype)
    g = []
    for k in range(3):
        e = o.clone()
        e[k] = eps
        g.append(air(p + e, sc) - air(p - e, sc))
    n = torch.stack(g, -1)
    return -n / n.norm(dim=-1, keepdim=True).clamp_min(1e-9)   # points into the air


def march(ro, rd, sc, max_steps=96, tmax=40.0, eps=1.2e-3):
    """Sphere-trace from inside the air to the first surface."""
    t = torch.full(rd.shape[:-1], 1e-3, device=rd.device, dtype=rd.dtype)
    hit = torch.zeros_like(t, dtype=torch.bool)
    for _ in range(max_steps):
        p = ro + t[..., None] * rd
        d = -air(p, sc)                       # distance to the nearest surface
        newhit = (d < eps) & (~hit)
        hit = hit | newhit
        t = torch.where(hit, t, t + torch.clamp(d, min=eps * 0.5) * 0.92)
        if bool(hit.all()) or bool((t > tmax).all()):
            break
    return t.clamp(max=tmax), hit


def soft_shadow(ro, rd, sc, k=14.0, tmin=0.06, tmax=14.0, steps=36):
    """Architectural occlusion with a penumbra, iq-style. 1 = unoccluded.

    `tmax` may be a per-ray tensor. It MUST be, for light coming through the
    window: everything beyond the outer face of the wall is "solid" as far as
    the SDF is concerned, so a shadow ray allowed to march out of the building
    reports itself blocked and the entire projected light pool disappears. The
    march is therefore stopped at the window plane, and what happens beyond it
    is the analytic aperture + glass test's job.
    """
    res = torch.ones(rd.shape[:-1], device=rd.device, dtype=rd.dtype)
    t = torch.full_like(res, tmin)
    tmax = torch.as_tensor(tmax, device=rd.device, dtype=rd.dtype).expand_as(res)
    alive = torch.ones_like(res, dtype=torch.bool) & (tmax > tmin)
    for _ in range(steps):
        p = ro + t[..., None] * rd
        h = -air(p, sc)
        res = torch.where(alive, torch.minimum(res, (k * h / t.clamp_min(1e-4)).clamp(0, 1)), res)
        alive = alive & (h > 1.5e-3) & (t < tmax)
        t = torch.where(alive, t + h.clamp(0.02, 0.6), t)
        if not bool(alive.any()):
            break
    return res.clamp(0, 1)


def ao(p, n, sc, steps=5, radius=0.55):
    """Cheap SDF ambient occlusion; accounts for the new relief geometry."""
    occ = torch.zeros(p.shape[:-1], device=p.device, dtype=p.dtype)
    w = 1.0
    for i in range(1, steps + 1):
        h = radius * i / steps
        d = -air(p + n * h, sc)
        occ = occ + (h - d.clamp(max=h)) * w
        w *= 0.72
    # a floor of 0.30: real rooms are not pitch black inside a shallow recess,
    # and this term only modulates the *indirect* fill
    return (1.0 - 1.15 * occ / radius).clamp(0.30, 1.0)


def material(p, n, sc):
    """Material id per hit point: 0 floor, 1 wall, 2 vault, 3 stone, 4 reveal, 5 metal (candlesticks, sconces,
    lamp), 6 wax, 7 altar, 8 lamp glass."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    mid = torch.ones_like(x)                                   # wall
    mid = torch.where(y > sc.springing + 0.02, torch.full_like(mid, 2.0), mid)   # vault
    flat = n[..., 1] > 0.88
    mid = torch.where(flat & (y < sc.step_h + 0.02), torch.zeros_like(mid), mid)  # floor
    mid = torch.where(flat & (y > sc.step_h - 0.02) & (y < sc.step_h + 0.02) &
                      (z < sc.step_depth + 0.02), torch.full_like(mid, 0.0), mid)
    # stone details: string course, pilasters, step riser, surround
    near_string = (y - sc.string_y).abs() < sc.string_h * 0.5 + 0.03
    near_pil = torch.zeros_like(x, dtype=torch.bool)
    for i in range(sc.n_pilasters):
        zc = sc.pilaster_first_z + i * sc.pilaster_spacing
        near_pil = near_pil | ((z - zc).abs() < sc.pilaster_w * 0.5 + 0.03)
    side = x.abs() > sc.half_width - sc.pilaster_d - 0.05
    mid = torch.where(side & (near_string | (near_pil & (y < sc.springing))),
                      torch.full_like(mid, 3.0), mid)
    riser = (z - sc.step_depth).abs() < 0.05
    mid = torch.where(riser & (y < sc.step_h + 0.02), torch.full_like(mid, 3.0), mid)
    if getattr(sc, "frame", False):
        mid = torch.where((frame_sdf(x, y, z, sc) < 0.006) & (z > -0.01), torch.full_like(mid, 3.0), mid)
    else:
        inwall = z < sc.surround_d + 0.02
        mid = torch.where(inwall & (lancet2d(x, y, sc) < sc.surround_w + 0.03) &
                          (lancet2d(x, y, sc) > -0.02), torch.full_like(mid, 3.0), mid)
    mid = torch.where(z < -0.01, torch.full_like(mid, 4.0), mid)   # inside the reveal
    if getattr(sc, "candles", False):                              # 5 candlestick (bronze), 6 wax
        st_, wx_ = candle_parts(x, y, z, sc)
        mid = torch.where(st_ < 0.008, torch.full_like(mid, 5.0), mid)
        mid = torch.where((wx_ < 0.008) & (wx_ <= st_), torch.full_like(mid, 6.0), mid)
    if any(getattr(sc, k, False) for k in ("sconces", "altar", "lamp", "votives")):
        me, wx2, al, lg = detail_parts(x, y, z, sc)                # 5 metal, 6 wax, 7 altar, 8 lamp glass
        mid = torch.where(me < 0.008, torch.full_like(mid, 5.0), mid)
        mid = torch.where(wx2 < 0.008, torch.full_like(mid, 6.0), mid)
        mid = torch.where(al < 0.008, torch.full_like(mid, 7.0), mid)
        mid = torch.where(lg < 0.008, torch.full_like(mid, 8.0), mid)
    return mid
