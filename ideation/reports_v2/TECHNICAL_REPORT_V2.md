> *Historical report, kept as written. Paths have since moved: `reports/` → `ideation/reports_v1/`, `reports/v2/` → `ideation/reports_v2/`, `viewer/` → `ideation/viewer_v1/`, `assets/window_*` → `ideation/window_v1/`.*

# Living Light v2 — realism, glass optics and visible sun/moon

Upgrade of `/root/CreativeGen/livinglight/`. **v1 is untouched**: v2 lives in
`src/v2/`, `outputs/v2/`, `viewer2/`, `reports/v2/`. The generated
`rose_celestial` artwork was **not regenerated** — SDXL was not run at all in
this stage. Every change is optical, geometric or radiometric.

---

## 1. The glass (Experiment A)

**Diagnosis.** v1 read transmittance straight off the SDXL painting's
luminance. A generated *backlit* painting carries tone mapping, painted
shading and specular highlights, none of which are optical density. The whole
window passed **14.8 %** of the light falling on it, so the room could never be
bright and the glass read as an opaque painted mosaic.

**Fix: separate the two quantities a glazier separates.**

| | source |
|---|---|
| **Chromaticity** — *which* wavelengths pass | taken from SDXL, preserved exactly: `c = rgb / max(rgb)` |
| **Density** — *how much* passes | **not** from painted luminance. From colour saturation, the physical proxy for colourant loading: `T_peak = 0.88 − 0.46·s^1.15` |

Then `tau = c · T_peak · (1−R)²` with `R = 0.0426` for the two air/glass
interfaces at `n = 1.52`.

| luminous transmittance | v1 | v2 |
|---|---|---|
| mean | 0.173 | **0.288** |
| 5th / 50th / 95th pct | 0.019 / 0.117 / 0.518 | **0.098 / 0.242 / 0.625** |
| whole window passes | 14.8 % | **22.8 %** |

Published luminous transmittances for antique cathedral glass sit in roughly
the 0.1–0.8 band, which is what v2 produces and v1 did not.

Three effects v1 lacked:
- **Surface.** Schlick–Fresnel at n = 1.52 over a gently wavy normal map, so
  the glass reads as polished rather than as a printed card.
- **Thickness.** The painting's *high-frequency* variation is kept as real
  mottle; its *low-frequency* variation is divided out, because that is the
  painter's shading, not the glass. (Separated by a Gaussian at ⅓ of a cell.)
- **Scatter.** A per-cell scatter weight, higher for denser glass, which drives
  both the soft window glow and how much the solar disc is diffused.

**The glass is identical under sun and moon.** `tau`, roughness and scatter are
never touched by time of day; only the light falling on them changes.

![glass](fig_glass_closeup.png)

---

## 2. The window is a window, not a lamp

v1 shaded the glass as `tau × (total illuminance)/π` — a uniform panel that
glowed the same whatever was behind it. v2 shades it as

    L = tau(u,v) · L_exterior(ray direction)

where `L_exterior` is a real sky radiance field: a horizon-brightened gradient
normalised so its horizontal illuminance equals `sunsky.sky_E`, a ground term
below the horizon, and **actual solar and lunar discs** of radiance `E / Ω`
with `Ω = π·r²`. The sun is therefore ~4×10⁵ brighter than the sky, as it is.

Consequences, all free rather than authored:
- the glass brightens where the sky behind it is bright;
- the solar disc becomes **visible through the coloured glass** when the
  geometry puts it there, filtered by whichever cells it is behind and
  occluded by the lead lines;
- the diffusing fraction of each cell softens the disc, as antique glass does.

### When can the disc actually be seen? (Gate 6)

From the fixed camera the window subtends **elevation −5.3°…24.2°, azimuth
174.5°…195.0°**. So:

| date | sun | moon |
|---|---|---|
| March equinox | culminates 41.4° due south — **misses by 17.2°** | culminates 41.5° — **misses by 17.5°** |
| December solstice | **18.0° due south at 13:12 — VISIBLE** | 64.7° — misses by 40.6° |
| June solstice | 64.6° — misses by 40.6° | **17.7° due south at 01:30 — VISIBLE** |

This is an emergent result, not a staged one: the sun hangs in the window at
midwinter noon, the full moon hangs in it at midsummer midnight, and at the
equinox neither does because both pass too high. The viewer exposes the date as
a control and states which case applies. The window's own **painted** sun and
crescent-moon motifs are fixed and never animated; the read-out says explicitly
when the astronomical body is in the aperture.

![discs](fig_discs.png)

---

## 3. Architecture and composition (Experiment D)

v1 was a six-plane box. v2 is a **sphere-traced signed distance field**
(`src/v2/sdf2.py`): a pointed barrel vault (cross-section is a gothic arch with
`c = (rise²−a²)/2a`, `R = a+c`), a blind arcade of recessed niches, pilasters, a
string course at the springing, a moulded window surround, a deep stone reveal
and a sanctuary step.

Two SDF traps worth recording, both of which sealed the scene:
- `min(rect, arch)` for the cross-section **collapses to zero along the
  springing line**, so every ray stopped dead at y = 2.80 m. Replaced by exact
  distance-to-boundary-curves plus an inside test.
- The aperture slab and the nave slab originally *touched* at z = 0, so both
  SDFs were zero there and the window was sealed shut. The aperture slab now
  deliberately overlaps the nave.

Room: **346 m²** of interior surface against v1's 551 m², window **3.4 × 5.1 m**.
The camera was chosen from four rendered candidates
(`fig_composition.png`): closer than v1, slightly off axis, low enough to keep
the light pool on the step and floor in frame.

Because the camera never moves, the **entire primary G-buffer — position,
normal, material, ambient occlusion — is time-invariant and traced once**, then
reused for every frame of the day.

---

## 4. Daytime brightness (Experiment B)

Four separate causes, fixed separately:

1. **Transmittance** 14.8 % → 22.8 % (§1).
2. **Enclosure** 551 m² → 346 m², and albedos raised to limewashed-plaster
   values (walls 0.72, vault 0.66, floor 0.40, stone 0.56).
3. **A real energy bug.** Only 65 % of the window's flux was landing on the
   radiosity patch set: the sanctuary step had **no patches at all** and the
   floor patches beneath it were buried inside solid stone. Adding the step top
   and riser and dropping the buried patches took it to **79 %** — the residual
   21 % is the 0.6 m stone reveal genuinely clipping the beam, which is
   physical, not an error.
4. **Tone mapping, not brightness.** Raising exposure alone made the glass go
   pale, because per-channel ACES desaturates as soon as two channels clip.
   v2 applies the curve to *luminance* and carries chromaticity through, with
   desaturation confined to the top 20 % of the range so that only genuinely
   over-bright things — the solar disc — burn to white.

Result: noon wall illuminance **≈ 1045 lux** with the architecture clearly
readable, while the glass keeps its colour.

Interreflection is 6 bounces of patch radiosity on the real nave surfaces
(1080 patches, form-factor row sums 0.98, exact reciprocity), modulated per
pixel by SDF ambient occlusion to carry the relief the patch set does not
represent. **Documented approximation.**

---

## 5. Sun versus moon (Experiment E)

Nothing about the glass changes between them. What differs:

| | sun (13:00 equinox) | full moon (01:00 equinox) |
|---|---|---|
| on the glass | 72 klx | 0.237 lx |
| physical ratio | **303,375 : 1** — unchanged from v1, not equalised | |
| fixed exposure | correctly exposed | essentially black |
| cinematic exposure | +0.0 EV | +15.4 EV, prints ~7 : 1 darker |
| disc glare | blazing, large corona | small, weak halo |
| colour | Rayleigh-reddened at low sun | lunar regolith ≈ 4100 K, **not** an arbitrary blue |

Moonlight is modelled as reflected sunlight with the moon's own slight
reddening; the *perceived* coolness of night is produced by the sky colour
model and the labelled cinematic exposure, never by assigning the moon a blue
physical spectrum.

---

## 6. The floor reflection (Experiment C)

Kept, and separated from the transmitted projection — `--passes` writes them as
different buffers:

![passes](fig_passes.png)

- **Pass 2, direct coloured transmission**: moves with the sun.
- **Pass 4, specular window reflection**: stays where the fixed camera, window
  and floor plane put it.

The lobe is a rough dielectric with Schlick Fresnel **and a Smith-GGX
shadowing–masking term** (without it Fresnel alone drives grazing reflection
toward 1.0 and the floor behaves like a mirror), 24 Gaussian-weighted taps
whose footprint grows with reflected path length and is stretched 2.6× along
the view direction, and no hard aperture clip on the region — clipping the
region is what previously pinned a rectangular sticker on the floor. The
flagstone texture and mortar joints remain visible through it, and its
brightness and colour follow the window's own illumination.

---

## 7. The interactive viewer

`viewer2/` — the same SDF, glass model, sky radiance, light transport and tone
curve, re-implemented in a WebGL2 fragment shader. All constants are generated
from `scene2.py` by `src/v2/export2.py`.

**Verified in a real browser** (headless Chromium, 1280×720): compiles clean,
**zero console errors**, every control works, and the page's astronomy
self-check reproduces the Python model to **4.9×10⁻⁸ degrees**. The disc
read-out agrees with the offline geometric analysis on all three dates.

**Offline vs browser**, identical scene constants, 5 states:

| state | PSNR |
|---|---|
| noon (equinox) | 21.9 dB |
| morning | 24.1 dB |
| moonlit night | 32.6 dB |
| winter solstice, sun in window | 22.7 dB |
| summer solstice, moon in window | 34.6 dB |
| **mean** | **27.2 dB** |

Two deliberate differences: the shader substitutes a fitted average-
interreflection term (8.1 % mean fit error) for the 6-bounce radiosity, and an
analytic `E·k/(θ²+s²)` glare for the offline Gaussian bloom pass. Both are why
the daytime frames differ most and the night frames least.

![viewer](fig_viewer_vs_offline.png)

---

## 8. Performance

| | |
|---|---|
| offline, first frame 1280×720 | 2.88 s (SDF G-buffer traced once) |
| offline, every subsequent frame | **1.35 s**, peak **3.90 GiB** |
| 24 h video, 720 frames × 2 exposures | ~16 min |
| browser, full quality | live; drops to half resolution while dragging |
| SDXL | **not run in v2 at all** |

---

## 9. Limitations

1. **The learned relighter was not retrained and is not valid for v2.** Its
   conditioning distribution (v1 room, v1 glass, v1 exposure) no longer
   matches. v1's controlled experiment already showed that the SDXL refinement
   it distils *degrades* projected-light fidelity (92 % → 30 % pattern
   retention as strength rises), and v2's problems were optical and geometric,
   so retraining was judged not to solve a demonstrated problem. The v1
   result stands on its own; no v2 claim is made.
2. Interreflection ignores the relief geometry except through AO, and the
   viewer replaces it entirely with a fitted uniform term.
3. The architectural shadow is one soft-shadow march per light, decoupled from
   the per-sample glass transmittance; it is evaluated at half resolution and
   upsampled.
4. Browser frame rate on real GPU hardware is still unmeasured — the only GL
   available here is SwiftShader software rasterisation.
5. One clear-sky model; no cloud, no overcast.
6. The moon remains an idealised full moon on the ecliptic.

## 10. Reproduce

```bash
conda activate creativegen && export HF_HOME=/root/CreativeGen/checkpoints/hf
cd /root/CreativeGen/livinglight
python src/v2/glass2.py                                   # optical material
python src/v2/scene2.py                                   # geometry check
python src/v2/render2.py --width 1280 --times 8.5 13.0 17.75 1.0 --passes
python src/v2/export2.py                                  # viewer constants
python src/v2/cycle2.py --seconds 24 --fps 30             # video
```
