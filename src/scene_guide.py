"""Living Light - conditioning buffers for the generative stages.

Everything here is derived from the renderer's own geometry buffers, so the
conditions handed to SDXL describe exactly the scene that was traced.

Two kinds of buffer:

  * TIME-INVARIANT. The camera and the architecture never move, so the line
    guide, the surface normals and the depth are computed once and shared by
    every time of day. The line guide is white-on-black - rooflines, corners,
    the window reveal and every lead line, placed where the camera actually
    sees them - which is precisely the condition our line/sketch ControlNet was
    trained on. Sharing one guide across all times is the single strongest
    lever for temporal consistency: the architecture is literally pinned.

  * TIME-VARYING. The tone-mapped physical render, the direct-beam irradiance
    map (the colour the window is actually throwing), and a binary mask of
    where direct light lands. These carry the lighting state.
"""
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import render as R


class SceneGuide:
    def __init__(self, glass, sc, design, device=None):
        self.glass = glass
        self.sc = sc
        self.design = design
        self.device = device or R.DEV
        self._static = None

    def static(self):
        """Line guide, normals and depth. Computed once; identical for all t."""
        if self._static is not None:
            return self._static
        sc, glass = self.sc, self.glass
        import sunsky_v1 as sunsky
        st = sunsky.state(13.0)
        _, aux = R.render(glass, st, sc, dict(shadow_samples=4, area_samples=16))
        face = aux["face"].cpu().numpy()
        P = aux["P"].cpu().numpy()
        N = aux["N"].cpu().numpy()
        depth = aux["depth"].cpu().numpy()
        H, W = face.shape

        lines = np.zeros((H, W), np.uint8)
        # 1. room edges: wherever the visible face changes
        f = face.astype(np.int16)
        e = ((np.abs(np.diff(f, axis=0, prepend=f[:1])) > 0)
             | (np.abs(np.diff(f, axis=1, prepend=f[:, :1])) > 0))
        lines[e] = 255
        # 2. the window: aperture outline and every lead line, in camera space
        u = (P[..., 0] - sc.wx0) / (sc.wx1 - sc.wx0)
        v = (P[..., 1] - sc.wy0) / (sc.wy1 - sc.wy0)
        lead = cv2.imread(os.path.join(ROOT, "outputs", "designs", self.design,
                                       "cartoon_lead.png"), 0)
        ap = cv2.imread(os.path.join(ROOT, "outputs", "designs", self.design,
                                     "aperture.png"), 0)
        lh, lw = lead.shape
        px = np.clip((u * (lw - 1)).astype(np.int32), 0, lw - 1)
        py = np.clip(((1 - v) * (lh - 1)).astype(np.int32), 0, lh - 1)
        inwin = (face == 4) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        apm = inwin & (ap[py, px] > 127)
        lines[apm & (lead[py, px] > 127)] = 255
        # aperture silhouette
        ab = (apm.astype(np.uint8) * 255)
        lines[cv2.morphologyEx(ab, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = 255
        # 3. flagstone joints on the floor, which give the eye a ground plane
        fm = face == 0
        gx = np.mod(P[..., 0] / 0.85, 1.0)
        gz = np.mod(P[..., 2] / 0.85, 1.0)
        joint = fm & ((gx < 0.02) | (gx > 0.98) | (gz < 0.02) | (gz > 0.98))
        lines[joint] = 255

        guide = cv2.cvtColor(lines, cv2.COLOR_GRAY2RGB)
        nrm = ((N * 0.5 + 0.5) * 255).astype(np.uint8)
        d = depth.copy()
        d = (d - d.min()) / max(d.max() - d.min(), 1e-6)
        dep = (255 * (1 - d)).astype(np.uint8)
        self._static = {"guide": guide, "lines": lines, "normals": nrm,
                        "depth": dep, "face": face, "P": P}
        return self._static

    def dynamic(self, t, mode="cinematic", cfg=None):
        """Physical render plus the lighting buffers at time `t`."""
        import sunsky_v1 as sunsky
        cfg = cfg or dict(shadow_samples=20, area_samples=121)
        st = sunsky.state(float(t))
        lin, aux = R.render(self.glass, st, self.sc, cfg)
        ev = float(sunsky.cinematic_ev(st)) if mode == "cinematic" else 0.0
        img = R.to_png(R.tonemap(lin, R.EXPOSURE_FIXED * (2.0 ** ev)))
        beam = aux["E_beam"]
        bmax = float(beam.max())
        beam_img = R.to_png(R.tonemap(beam, (1.0 / bmax) * 1.4) if bmax > 0
                            else beam)
        lit = (beam.mean(-1) > max(bmax * 0.02, 1e-20)).float().cpu().numpy()
        return {"rgb": img, "beam": beam_img, "lit": (lit * 255).astype(np.uint8),
                "linear": lin, "aux": aux, "state": st, "ev": ev}


def light_phrase(st, moon_on=True):
    """A short, deterministic description of the physical lighting state."""
    import numpy as np
    sun_e = float(st["sun_E"]) * float(st["sun_cos_window"])
    moon_e = float(st["moon_E"]) * float(st["moon_cos_window"]) if moon_on else 0.0
    alt = float(st["sun_alt"])
    if sun_e > 1e-4:
        rgb = np.asarray(st["sun_rgb"], float)
        warm = rgb[2] < 0.6
        if alt > 30:
            return "flooded with bright midday sunlight through the window"
        if alt > 12:
            return ("lit by warm low sunlight through the window" if warm
                    else "lit by clear morning sunlight through the window")
        return "lit by deep golden low-angle sunlight raking through the window"
    if moon_e > 1e-9:
        return "lit only by pale cool full moonlight through the window"
    if float(st["sky_E"]) > 3e-4:
        return "lit by dim blue twilight through the window, no direct sun"
    return "almost dark, lit only by faint starlight through the window"
