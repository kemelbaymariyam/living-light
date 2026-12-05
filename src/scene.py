"""Living Light - the chapel. Fixed geometry, fixed camera, for every time of day.

World axes: +X east, +Y up, +Z north (right-handed). The window is in the
z = 0 wall and faces **south**, so its outward normal is (0, 0, -1) and the
interior of the chapel occupies z > 0.

The south wall is 0.55 m of stone, and the window opening is a prism through
it. That reveal is the "architectural framing": when the sun is off-axis the
outer edge of the opening crops the beam, so the projected patch carries a
hard-edged moving frame around the glass pattern. It is the reason the light
pool is not simply the window pattern pasted onto the floor.
"""
import math
from dataclasses import dataclass, field, asdict


@dataclass
class Camera:
    eye: tuple = (1.10, 1.62, 11.80)
    target: tuple = (0.48, 1.78, 0.60)
    up: tuple = (0.0, 1.0, 0.0)
    fov_h_deg: float = 69.0
    width: int = 1280
    height: int = 720

    def basis(self):
        import numpy as np
        e = np.array(self.eye, float)
        t = np.array(self.target, float)
        f = t - e
        f /= np.linalg.norm(f)
        up = np.array(self.up, float)
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        return e, f, r, u


@dataclass
class Scene:
    # room box
    x0: float = -4.50
    x1: float = 4.50
    y0: float = 0.00
    y1: float = 7.20
    z0: float = 0.00          # window wall (inner face)
    z1: float = 13.00         # wall behind the camera
    wall_thickness: float = 0.55

    # window aperture in the z = 0 wall
    win_w: float = 3.10
    win_h: float = 4.65
    win_cx: float = 0.00
    win_sill: float = 1.05

    # materials (diffuse albedo, linear)
    albedo_floor: tuple = (0.330, 0.305, 0.270)
    albedo_wall: tuple = (0.600, 0.570, 0.520)
    albedo_ceiling: tuple = (0.520, 0.500, 0.470)
    albedo_reveal: tuple = (0.620, 0.590, 0.540)
    n_bounces: int = 4
    floor_gloss: float = 0.16          # worn, lightly polished flagstones
    floor_gloss_rough: float = 0.150   # angular spread of the lobe, radians
    floor_gloss_aniso: float = 2.8     # grazing-angle stretch of the lobe
    floor_gloss_taps: int = 24         # too few taps give ghost copies, not blur
    floor_gloss_alpha: float = 0.30    # GGX roughness for shadowing-masking

    # glass / light transport
    glass_diffuse_frac: float = 0.26   # antique glass scatters this much of the
                                       # direct beam into a soft window glow
    glass_scatter_rad: float = 0.0115  # extra angular spread, radians
    sun_angular_radius: float = 0.00465
    moon_angular_radius: float = 0.00452

    camera: Camera = field(default_factory=Camera)

    @property
    def wx0(self):
        return self.win_cx - self.win_w / 2

    @property
    def wx1(self):
        return self.win_cx + self.win_w / 2

    @property
    def wy0(self):
        return self.win_sill

    @property
    def wy1(self):
        return self.win_sill + self.win_h

    def as_dict(self):
        d = asdict(self)
        d["window_rect"] = [self.wx0, self.wy0, self.wx1, self.wy1]
        d["room_m"] = [self.x1 - self.x0, self.y1 - self.y0, self.z1 - self.z0]
        return d


SCENE = Scene()
