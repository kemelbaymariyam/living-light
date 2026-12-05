"""Living Light v2 - the chapel, as a single source of truth.

Every number the offline renderer and the WebGL shader need lives here and is
exported to the viewer by export2.py, so the two cannot drift apart.

The v1 room was a plain rectangular box. v2 is a small vaulted chapel whose
cross-section is a pointed gothic arch extruded along the nave, with a blind
arcade, pilasters, a string course, a moulded window surround and a shallow
sanctuary step. It is described as a signed distance field (sdf2.py) rather
than six planes, which is what lets the architecture exist at all.

Geometry note: a pointed (rather than depressed) vault needs rise > half-width.
With half-width a and springing ys, the two arcs have
    c = (rise^2 - a^2) / (2a),  R = a + c,  centres at (-+c, ys)
and they meet at a point at (0, ys + rise).
"""
import math
from dataclasses import dataclass, field, asdict


@dataclass
class Camera:
    # chosen from four rendered candidates (ideation/reports_v2/fig_composition.png):
    # closer than v1 so the window reads as the centrepiece, slightly off axis,
    # low enough that the light pool on the step and floor stays in frame.
    eye: tuple = (0.80, 1.58, 9.60)      # KAIST version: 0.9 m further back and tilted up ~6 deg so the whole
    target: tuple = (0.22, 2.56, 0.60)   # arched head and its frame stay in view, floor pool still in frame
    up: tuple = (0.0, 1.0, 0.0)
    fov_h_deg: float = 70.0
    width: int = 1280
    height: int = 720

    def basis(self):
        import numpy as np
        e = np.array(self.eye, float)
        f = np.array(self.target, float) - e
        f /= np.linalg.norm(f)
        r = np.cross(f, np.array(self.up, float))
        r /= np.linalg.norm(r)
        return e, f, r, np.cross(r, f)


@dataclass
class Scene2:
    # ---- nave cross-section (pointed barrel vault) ----
    half_width: float = 3.20
    springing: float = 2.80
    rise: float = 3.60                 # apex = springing + rise = 6.40
    depth: float = 11.20               # z = 0 (window wall) .. depth
    wall_thickness: float = 0.60

    # ---- window ----
    win_w: float = 2.115              # the glass opening of the windows from text (both cropped to w/h 0.45);
                                       # 2.040 for the photo-guided winter window (w/h 0.434)
    win_h: float = 4.70               # 4.70 m tall leaves ~0.5 m of starry lunette above the carved frame
    win_cx: float = 0.00
    win_sill: float = 0.70
    win_shape: str = "round"           # "round" (KAIST window) or "lancet" (original)
    surround_w: float = 0.26           # moulded band around the opening (original flat surround, frame=False)
    surround_d: float = 0.10
    frame: bool = True                 # carved stone frame standing proud of the wall (replaces the flat band)
    frame_rebate: float = 0.018        # the stone laps over the glass edge: the glass sits in a groove
    frame_w: float = 0.34              # width of the frame band round the opening
    frame_d: float = 0.14              # how far its face stands out from the wall
    frame_round: float = 0.04          # edge rounding of the band
    roll_r: float = 0.085              # roll moulding along the inner edge
    roll_s: float = 0.09               # its centre, measured out from the opening
    hood_r: float = 0.045              # hood (drip) moulding over the arch
    hood_s: float = 0.44

    # ---- architecture ----
    pilaster_w: float = 0.46
    pilaster_d: float = 0.17
    pilaster_spacing: float = 2.20
    pilaster_first_z: float = 1.70
    n_pilasters: int = 3
    string_y: float = 2.80             # moulding at the springing
    string_h: float = 0.16
    string_d: float = 0.11
    niche_d: float = 0.20              # blind arcade recess depth
    niche_w: float = 1.45
    niche_y0: float = 0.95
    niche_h: float = 1.55
    step_depth: float = 1.70           # sanctuary platform under the window
    step_h: float = 0.32

    # ---- candles (KAIST version): two candlesticks on the sanctuary step, either side of the window ----
    candles: bool = True
    candle_x: float = 1.80             # |x| of the two candlesticks
    candle_z: float = 0.55             # distance from the window wall
    candle_cd: float = 1.5             # luminous intensity of one flame (cd); a thick church candle
    sconces: bool = True               # a candle sconce on the front face of every pilaster
    sconce_y: float = 2.05             # height of the sconce's drip pan
    sconce_cd: float = 0.6             # a slimmer wall candle
    altar: bool = True                 # stone altar on the step, with an SDXL-painted frontal and linen top
    altar_w: float = 1.50
    altar_d: float = 0.62
    altar_h: float = 0.92              # above the step
    altar_z: float = 0.95              # centre, from the window wall
    lamp: bool = False                 # sanctuary lamp: red glass, hanging from the vault, always lit (off)
    variant: str = "a"                 # chapel setting: "a" crimson altar + wall sconces; "b" Marian chapel
    votives: bool = False              # two tiered votive-candle stands beside the step (setting b)
    votive_x: float = 2.30
    votive_z: float = 2.35
    votive_cd: float = 0.25            # one small votive candle
    carpet: bool = False               # a runner carpet down the nave to the step (setting b)
    lamp_pos: tuple = (-1.55, 3.55, 1.45)
    lamp_cd: float = 0.20

    # ---- materials (linear albedo) ----
    albedo_floor: tuple = (0.400, 0.372, 0.336)     # pale limestone flags
    albedo_wall: tuple = (0.720, 0.692, 0.640)      # limewashed plaster
    albedo_vault: tuple = (0.660, 0.636, 0.596)
    albedo_stone: tuple = (0.560, 0.530, 0.480)     # dressed stone details
    n_bounces: int = 6

    # ---- floor specular ----
    floor_gloss: float = 0.17
    floor_gloss_rough: float = 0.135
    floor_gloss_aniso: float = 2.6
    floor_gloss_taps: int = 24
    floor_gloss_alpha: float = 0.28

    # ---- glass / light transport ----
    glass_scatter_gain: float = 1.0    # scales the per-cell scatter from the asset
    glass_diffuse_frac: float = 0.38   # beam energy antique glass scatters
    glass_scatter_rad: float = 0.0125
    glass_spec: float = 1.0            # Fresnel highlight strength on the glass
    sun_angular_radius: float = 0.00465
    moon_angular_radius: float = 0.00452
    bloom_strength: float = 0.55
    bloom_radius_px: float = 26.0

    camera: Camera = field(default_factory=Camera)

    # ---- derived ----
    @property
    def wx0(self): return self.win_cx - self.win_w / 2
    @property
    def wx1(self): return self.win_cx + self.win_w / 2
    @property
    def wy0(self): return self.win_sill
    @property
    def wy1(self): return self.win_sill + self.win_h
    @property
    def apex(self): return self.springing + self.rise
    @property
    def arc_c(self):
        a, r = self.half_width, self.rise
        return (r * r - a * a) / (2 * a)
    @property
    def arc_R(self): return self.half_width + self.arc_c

    def check(self):
        assert self.rise > self.half_width, "vault would be depressed, not pointed"
        assert self.wy1 < self.apex, "window pokes through the vault apex"
        return True

    def as_dict(self):
        d = asdict(self)
        d.update(window_rect=[self.wx0, self.wy0, self.wx1, self.wy1],
                 apex=self.apex, arc_c=self.arc_c, arc_R=self.arc_R)
        return d

    def surface_area(self):
        """Approximate interior surface area, for the interreflection model."""
        a, ys, R, c = self.half_width, self.springing, self.arc_R, self.arc_c
        ang = math.atan2(self.rise, c) if c != 0 else math.pi / 2
        arc_len = 2 * R * ang
        perim = 2 * a + 2 * ys + arc_len
        cross = 2 * a * ys + 0.5 * R * R * (2 * ang - math.sin(2 * ang)) + a * self.rise
        return perim * self.depth + 2 * cross


SCENE2 = Scene2()
SCENE2.check()

if __name__ == "__main__":
    s = SCENE2
    print(f"vault: half-width {s.half_width} springing {s.springing} apex {s.apex:.2f}")
    print(f"  arc centres at x = -+{s.arc_c:.3f}, R = {s.arc_R:.3f}")
    print(f"window {s.win_w} x {s.win_h}, sill {s.win_sill}, top {s.wy1:.2f}")
    print(f"interior surface area {s.surface_area():.0f} m^2  "
          f"(v1 box was 551 m^2)")
    import numpy as np
    e, f, r, u = s.camera.basis()
    pitch = math.degrees(math.asin(f[1]))
    fv = 2 * math.degrees(math.atan(math.tan(math.radians(s.fov_h_deg if hasattr(s,'fov_h_deg') else s.camera.fov_h_deg) / 2) * 9 / 16))
    print(f"camera pitch {pitch:+.2f} deg, vertical fov {fv:.1f} deg")
    top = math.degrees(math.atan2(s.wy1 - e[1], e[2]))
    print(f"  angle to window top {top:+.1f} deg (frame top {pitch + fv/2:+.1f})")


# each window has its own chapel setting: the same room, its own SDXL paintings (assets/chapel/<variant>/) and
# furnishings. "a": starry crimson-and-gold frescoes, crimson altar frontal, wall sconces. "b" (Madonna and Child):
# pale-blue Marian frescoes, ivory-and-gold frontal, votive-candle stands and a carpet runner instead of sconces.
VARIANTS = {"b": dict(variant="b", sconces=False, votives=True, carpet=True)}
DESIGN_VARIANT = {"church_simple_s3": "b"}


def for_design(design):
    sc = Scene2()
    for k, v in VARIANTS.get(DESIGN_VARIANT.get(design, "a"), {}).items():
        setattr(sc, k, v)
    return sc
