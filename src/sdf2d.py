"""Vectorised 2-D signed/unsigned distance primitives on a torch grid.

Everything here takes (X, Y) coordinate grids of the same shape and returns a
distance map of that shape. Distances are in the window's local UV units
(x in [0, 1] across the window, y in [0, H/W] from the sill upwards).
"""
import math
import torch

TAU = 2.0 * math.pi


def _dot2(x, y):
    return x * x + y * y


def circle(X, Y, cx, cy, r):
    """Unsigned distance to a circle *outline*."""
    return (torch.sqrt(_dot2(X - cx, Y - cy)) - r).abs()


def disk(X, Y, cx, cy, r):
    """Signed distance to a filled disk (negative inside)."""
    return torch.sqrt(_dot2(X - cx, Y - cy)) - r


def segment(X, Y, ax, ay, bx, by):
    """Unsigned distance to a line segment."""
    pax, pay = X - ax, Y - ay
    bax, bay = bx - ax, by - ay
    denom = bax * bax + bay * bay
    if denom < 1e-12:
        return torch.sqrt(_dot2(pax, pay))
    h = ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    return torch.sqrt(_dot2(pax - bax * h, pay - bay * h))


def polyline(X, Y, pts, closed=False):
    out = None
    n = len(pts)
    m = n if closed else n - 1
    for i in range(m):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        d = segment(X, Y, ax, ay, bx, by)
        out = d if out is None else torch.minimum(out, d)
    return out


def arc(X, Y, cx, cy, r, a0, a1):
    """Unsigned distance to a circular arc from angle a0 to a1 (radians, CCW).

    Exact: the closest point is either the angular projection onto the arc or
    one of the two endpoints.
    """
    dx, dy = X - cx, Y - cy
    rad = torch.sqrt(_dot2(dx, dy))
    ang = torch.atan2(dy, dx)
    span = (a1 - a0) % TAU
    delta = (ang - a0) % TAU
    on = delta <= span
    d_on = (rad - r).abs()
    e0x, e0y = cx + r * math.cos(a0), cy + r * math.sin(a0)
    e1x, e1y = cx + r * math.cos(a1), cy + r * math.sin(a1)
    d_e = torch.minimum(torch.sqrt(_dot2(X - e0x, Y - e0y)),
                        torch.sqrt(_dot2(X - e1x, Y - e1y)))
    return torch.where(on, d_on, d_e)


def round_cone(X, Y, ax, ay, bx, by, r1, r2):
    """Signed distance to a tapered capsule (Inigo Quilez's 2-D round cone)."""
    bax, bay = bx - ax, by - ay
    l2 = bax * bax + bay * bay
    if l2 < 1e-12:
        return torch.sqrt(_dot2(X - ax, Y - ay)) - r1
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pax, pay = X - ax, Y - ay
    y = pax * bax + pay * bay
    z = y - l2
    x2 = _dot2(pax * l2 - bax * y, pay * l2 - bay * y)
    y2 = y * y * l2
    z2 = z * z * l2
    k = math.copysign(1.0, rr) * rr * rr * x2
    d_cap_b = torch.sqrt(x2 + z2) * il2 - r2
    d_cap_a = torch.sqrt(x2 + y2) * il2 - r1
    d_side = (torch.sqrt((x2 * a2 * il2).clamp_min(0.0)) + y * rr) * il2 - r1
    out = d_side
    out = torch.where(torch.sign(y) * a2 * y2 < k, d_cap_a, out)
    out = torch.where(torch.sign(z) * a2 * z2 > k, d_cap_b, out)
    return out


def ellipse_outline(X, Y, cx, cy, rx, ry, rot=0.0):
    """Approximate unsigned distance to a rotated ellipse outline."""
    c, s = math.cos(-rot), math.sin(-rot)
    dx, dy = X - cx, Y - cy
    u = dx * c - dy * s
    v = dx * s + dy * c
    k = torch.sqrt(_dot2(u / rx, v / ry))
    return (k - 1.0).abs() * min(rx, ry)


def ellipse_disk(X, Y, cx, cy, rx, ry, rot=0.0):
    """Approximate signed distance to a filled rotated ellipse."""
    c, s = math.cos(-rot), math.sin(-rot)
    dx, dy = X - cx, Y - cy
    u = dx * c - dy * s
    v = dx * s + dy * c
    k = torch.sqrt(_dot2(u / rx, v / ry))
    return (k - 1.0) * min(rx, ry)


def leaf_outline(X, Y, cx, cy, length, width, rot):
    """Unsigned distance to an almond/vesica leaf outline (two circular arcs)."""
    c, s = math.cos(-rot), math.sin(-rot)
    dx, dy = X - cx, Y - cy
    u = dx * c - dy * s
    v = dx * s + dy * c
    half = length * 0.5
    w = max(width * 0.5, 1e-4)
    r = (half * half + w * w) / (2.0 * w)
    off = r - w
    # upper arc: CCW from the right tip to the left tip; lower arc: the reverse
    d = torch.minimum(
        arc(u, v, 0.0, -off, r, math.atan2(off, half), math.atan2(off, -half)),
        arc(u, v, 0.0, off, r, math.atan2(-off, -half), math.atan2(-off, half)),
    )
    return d
