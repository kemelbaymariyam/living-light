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

    # --- moulded surround: a shallow wider recess around the opening ---
    sur = torch.maximum(lancet2d(x, y, sc) - sc.surround_w,
                        torch.maximum(-(z + 0.02), z - sc.surround_d))
    d = torch.minimum(d, sur)

    # --- blind arcade: recessed niches between the pilasters ---
    for i in range(sc.n_pilasters + 1):
        zc = sc.pilaster_first_z + (i - 0.5) * sc.pilaster_spacing
        if zc < 0.6 or zc > sc.depth - 0.6:
            continue
        for sx in (-1.0, 1.0):
            wx = sx * (sc.half_width + sc.niche_d * 0.5)
            nd = _box3(p, torch.tensor([wx, sc.niche_y0 + sc.niche_h * 0.5, zc],
                                       device=p.device, dtype=p.dtype),
                       torch.tensor([sc.niche_d * 0.5 + 0.02, sc.niche_h * 0.5,
                                     sc.niche_w * 0.5], device=p.device, dtype=p.dtype))
            d = torch.minimum(d, nd)

    # --- solids that eat into the air ---
    solid = torch.full_like(d, 1e9)
    # pilasters
    for i in range(sc.n_pilasters):
        zc = sc.pilaster_first_z + i * sc.pilaster_spacing
        for sx in (-1.0, 1.0):
            px = sx * (sc.half_width - sc.pilaster_d * 0.5)
            solid = torch.minimum(solid, _box3(
                p, torch.tensor([px, sc.springing * 0.5, zc], device=p.device, dtype=p.dtype),
                torch.tensor([sc.pilaster_d * 0.5 + 0.02, sc.springing * 0.5,
                              sc.pilaster_w * 0.5], device=p.device, dtype=p.dtype)))
    # string course along both walls at the springing
    for sx in (-1.0, 1.0):
        px = sx * (sc.half_width - sc.string_d * 0.5)
        solid = torch.minimum(solid, _box3(
            p, torch.tensor([px, sc.string_y, sc.depth * 0.5], device=p.device, dtype=p.dtype),
            torch.tensor([sc.string_d * 0.5 + 0.02, sc.string_h * 0.5, sc.depth * 0.5],
                         device=p.device, dtype=p.dtype)))
    # sanctuary step under the window
    solid = torch.minimum(solid, _box3(
        p, torch.tensor([0.0, sc.step_h * 0.5, sc.step_depth * 0.5],
                        device=p.device, dtype=p.dtype),
        torch.tensor([sc.half_width, sc.step_h * 0.5, sc.step_depth * 0.5],
                     device=p.device, dtype=p.dtype)))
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
    """Material id per hit point: 0 floor, 1 wall, 2 vault, 3 stone, 4 reveal."""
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
    inwall = z < sc.surround_d + 0.02
    mid = torch.where(inwall & (lancet2d(x, y, sc) < sc.surround_w + 0.03) &
                      (lancet2d(x, y, sc) > -0.02), torch.full_like(mid, 3.0), mid)
    mid = torch.where(z < -0.01, torch.full_like(mid, 4.0), mid)   # inside the reveal
    return mid
