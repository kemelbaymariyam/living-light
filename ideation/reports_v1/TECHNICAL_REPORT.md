> *Historical report, kept as written. Paths have since moved: `reports/` → `ideation/reports_v1/`, `reports/v2/` → `ideation/reports_v2/`, `viewer/` → `ideation/viewer_v1/`, `assets/window_*` → `ideation/window_v1/`.*

# Living Light — technical report

**A generative stained-glass installation driven by the sun and the moon.**

CreativeGen experiment, `/root/CreativeGen/livinglight/`. Previous CreativeGen
projects are untouched.

---

## 0. What is generated, what is computed, what is learned

This separation is the whole point of the project, so it comes first.

| Component | Origin |
|---|---|
| The window's **artwork** — palette, glass colour, painted detail | **Generated.** SDXL Base 1.0 + the team-trained line/sketch ControlNet. |
| The window's **structure** — lead lines, glass-cell identities | **Authored**, procedurally, *before* generation (`src/window_cartoon.py`). Not a network, and not segmentation of a generated image. |
| Per-cell **transmittance** | **Derived** from SDXL's painting by averaging inside each authored cell and calibrating to physical units. |
| Sun and moon **position and intensity** | **Computed.** NOAA/Meeus solar position; idealised full moon; Kasten–Young air mass; Rayleigh extinction. |
| **Coloured light transport** — projections, shadows, interreflection | **Computed.** A ray tracer written in torch (`src/render.py`). |
| **Surface appearance refinement** | **Generated.** SDXL img2img + the same ControlNet (Gate 4). |
| **Continuous relighting** | **Learned.** An 0.85 M-parameter residual CNN distilling the above (Gate 5). It is *not* a diffusion model and is not presented as one. |

No prohibited checkpoint was downloaded. Only `stabilityai/stable-diffusion-xl-base-1.0`
and `/root/CreativeGen/sdxl-line-sketch-controlnet` were used. IC-Light,
Neural Gaffer and similar relighting networks were neither used nor fine-tuned from.

---

## 1. Gate 1 — the generated window

### 1.1 Structure before generation

Three gothic lancet "cartoons" were authored as exact planar subdivisions using
2-D signed distance fields on the GPU (`src/sdf2d.py`, `src/window_cartoon.py`):
a lancet boundary from an equilateral gothic arch, a bordered field, iron saddle
bars, stone tracery, a figurative subject, and a Poisson-disc Voronoi mosaic for
the background glass. Connected-component labelling of the authored line art
yields every glass cell with an id, area, centroid and a **semantic identity**
(sky / rose petal / rose centre / star / border / tree / leaf …).

Lead widths follow real glazing practice rather than being decorative: field
came 7 mm, figure came 12 mm, iron saddle bar 16 mm, stone tracery 36 mm, on a
3.1 m window.

The selected design, `rose_celestial`, has **326 glass cells**, median cell size
**9.4 cm**, and 68.6 % of the aperture is open glass.

This ordering matters. Because the cells exist first, the ControlNet guide *is*
the cell structure, and the final asset's lead geometry is guaranteed to agree
with the artwork instead of being recovered by segmenting it afterwards.

### 1.2 Generation and selection

27 candidates (3 designs × 3 palette prompts × 3 seeds) at 768×1152, 24 steps
DPM++ 2M Karras, CFG 5.4, conditioning scale 1.0, control end 0.91. 4.1 s each,
**12.4 GiB peak**.

Scored on edge-F1 against the guide, mean per-cell saturation, hue entropy,
neighbour Lab contrast, luminance spread, and a *semantic separation* ratio
(do cells of different authored regions read as different glass?).

Edge F1 against its own guide: **0.55 – 0.73**. The ControlNet README reports
plain SDXL scoring ≈ 0 on its control metric; here the painted lead lines land
on the authored lead lines closely enough that overlaying them is visually exact
(`outputs/glass/rose_celestial/qc_alignment.png`).

**Selected:** `rose_celestial / jewel_s2024` — a golden sun above a crescent
moon. Its weighted score (4.32) was 10th of 27; I overrode the ranking on the
stated criterion *"suitability for lighting projection"*: it has the highest
per-cell saturation (0.57) and neighbour contrast (62.8) of all candidates and
the largest distinct cells, which is what survives projection across a room.
The scalar ranking weighted structural adherence most heavily, and the four
designs above it differ from it by less than the spread between seeds.
Second design shipped for comparison: `tree_celestial / forest_s190`.

### 1.3 From painting to physics

The SDXL window is generated *backlit*, so its pixel colour is approximately
(incident light) × (spectral transmittance). Transmittance is therefore read
straight off the painting: linearise sRGB, average inside each authored cell,
rescale so the palest glass transmits 0.62.

Result: mean transmittance **0.173**, percentiles 5/25/50/75/95 =
**0.019 / 0.044 / 0.117 / 0.243 / 0.518** — deep cobalt near 2 %, pale amber
near 50 %, which is what real antique glass does. The painting's within-cell
variation is retained as a mean-preserving mottle, so the projected pools of
light inherit the glass's texture, while each cell still casts one well-defined
colour as it physically must.

---

## 2. Gate 2 — the physical light field

### 2.1 Sun and moon

A **documented astronomical approximation**, not an artistic day cycle:
NOAA/Meeus solar position for **Chartres, France (48.4475 °N, 1.4878 °E), the
March 2026 equinox, CET**, window facing **south**. Verified: solar noon 12:54
local (correct for 1.49 °E in UTC+1), maximum altitude 39.9°.

The moon is an **idealised exact full moon** — ecliptic longitude = sun's + 180°,
so declination = −δ☉ and hour angle = H☉ + 12 h. The real moon's 5.14° orbital
inclination and libration are ignored; this is exact only for a full moon on the
ecliptic, and is labelled as such everywhere.

Irradiance: Kasten–Young air mass, Meinel clear-sky 1361·0.7^(AM^0.678) W/m²,
105 lm/W. Colour from per-channel Rayleigh extinction, so low sun reddens
because of physics rather than a hand-drawn gradient. Twilight and night
log-interpolate published horizontal illuminances (0° ≈ 400 lx, −6° ≈ 3.4 lx,
−12° ≈ 8×10⁻³ lx, −18° ≈ 6×10⁻⁴ lx, starlight ≈ 2×10⁻³ lx). Full moon at
zenith 0.32 lx.

**The sun-to-full-moon ratio that falls out is 303,375 : 1 and is not fudged.**

A pleasing consequence of the geometry: at the equinox the full moon is the
anti-sun, so at **01:00 it sits due south at 41.8°, exactly where the sun sits
at 13:00**. Night throws its pool of light on the same patch of floor as noon,
300,000× weaker and cooler.

### 2.2 Renderer

A ray tracer written directly in torch, because the one thing this project
cannot compromise on is **coloured transmission**: an ordinary opaque shadow map
cannot express it. For every surface point the shadow ray is traced *back* to
the window and multiplied by the glass transmittance at the exact crossing point.

- **Reveal.** The south wall is 0.55 m of stone. The beam must clear the
  aperture at **both** faces of the opening, so the stone reveal crops the beam
  and the projected patch carries a hard-edged moving frame — this is the
  architectural framing shadow.
- **Soft shadows.** 16–20 jittered directions inside the solar (0.27°) or lunar
  disc, convolved with the glass's own scatter (0.0115 rad), so the pattern
  softens with distance but stays readable.
- **Window as area light.** The sky, plus the 26 % of the beam antique glass
  scatters, re-emits diffusely from the glass; integrated over 100–144
  stratified aperture points with the proper cos/r² form factor.
- **Interreflection.** 4-bounce patch radiosity on 2 400 patches. The room is a
  convex empty box, so every patch sees every other and the form-factor matrix
  needs no visibility test — and since the geometry never moves it is built once
  and reused for every frame.
- **Floor.** Worn, lightly polished flagstone: a rough dielectric lobe with
  Schlick Fresnel **and a Smith-GGX shadowing–masking term**. The masking term
  matters — Fresnel alone drives the grazing reflection towards 1.0 and the
  floor behaves like a mirror, whereas on a rough surface most of those
  microfacets are occluded. The lobe is sampled with 24 Gaussian-weighted taps
  whose footprint grows with the reflected path length and is stretched 2.8×
  along the view direction, because grazing reflections smear. No hard aperture
  test is applied to the *region*: the blurred transmittance lookup is already
  zero outside the opening, and clipping the region instead would pin a
  razor-sharp rectangle on the floor however much the radiance inside it is
  blurred.

  This was wrong in the first version and is worth recording. The reflection's
  *geometry* was always correct — the mirror image of the window lands between
  z = 4.64 m (the sill) and z = 9.19 m (the apex), so its rectangular part is
  genuinely the window's rectangular lower half. But with only 5 taps across a
  wide footprint it produced ghost copies rather than a blur, and the hard
  region clip gave it a pasted-on silhouette. Fixing the lobe dropped its peak
  contribution from 0.0133 to 0.0045 and its edge energy from 39.6 to ~24.

**0.09 – 0.12 s per 1280×720 frame, 1.3 GiB peak.**

### 2.3 Exposure

Default is a **single fixed exposure constant for every hour**, so brightness is
physically comparable across the day. A separate, explicitly labelled
*cinematic* mode applies

    gain = (E_noon / E(t)) ** 0.85

normalised so noon needs no correction. Because the exponent is below 1, a
physical ratio R still prints as R^0.15: the true 303,375 : 1 ratio survives as
**7.1 : 1 on screen**. Night is visible but unmistakably night. The viewer and
the burnt-in video read-out always state the stops in use (+15.4 EV at 01:00).

### 2.4 Verification (`reports/gate2_lighting_verification.json`)

Three checks, none of which looks at the rendered picture; all compare the
renderer's direct-beam buffer with closed-form predictions from the light
direction alone, over 18 times of day.

| Check | Result |
|---|---|
| **Gating** — sun above the horizon but behind the wall must give *exactly* zero beam | **0 leaks / 6 such times.** Swept on the June solstice, when a south window really does have the sun behind it for hours; the sun was isolated because the idealised full moon is the anti-sun and legitimately lights the glass at those hours. |
| **Containment** — every lit pixel traced back along the light direction must land inside the aperture | **96.3 % mean, 83.6 % worst.** The shortfall is the penumbra: soft-shadow rays legitimately originate just outside the aperture edge. |
| **Pattern** — correlate the beam against the glass texture warped through the exact affine projection | **0.606 mean against its own glass vs 0.077 against a different design's glass** (max 0.160). An 8× separation: the projection provably carries *this* window. |

Predicted-vs-measured centroid error averaged 0.48 m (max 0.92 m), inflated by
camera-frustum clipping of patches that straddle two surfaces; the containment
test is the rigorous one.

Through the day the pattern sweeps **west wall → floor → east wall**, which is
correct for a south window, and is visible in `fig3_four_states.png`.

**Honest consequence of the orientation:** a south-facing window receives almost
no direct sun in the last hour before sunset (cos ≈ 0.05 at 18:30). The
"sunset" state is therefore shown at **17:45**, where the sun is low (12.6°),
strongly reddened by air mass, and still south enough to throw light. True
sunset is genuinely undramatic for this orientation and the report does not
pretend otherwise.

---

## 3. Gate 3 — the interactive viewer

`viewer/index.html` — self-contained, opens from `file://`, needs no server.

The slider does **not** crossfade cached diffusion images. The viewer
re-implements the renderer's light transport in a WebGL2 fragment shader: the
same ray/box intersection, the same double-aperture reveal test, the same glass
transmittance lookup, the same window area light, the same tone map. Sun and
moon positions are computed live in JS from the same NOAA code, and the page
self-checks that port against a generated Python reference table at load.

Every constant the shader needs is **generated from `scene.py` and `sunsky.py`**
by `src/export_viewer_data.py`, so the viewer and the offline renderer cannot
drift apart.

**The one approximation:** 4-bounce radiosity is too much machinery for a
fragment shader, so the viewer substitutes the classical average-interreflection
formula scaled by a constant fitted offline (k = 0.606, mean fit error 12.6 %).
`render.py` can run that *same* approximation, so the preview's fidelity is
measured with the very same code that produces the reference frames:

**Mean 64.6 dB PSNR against the offline reference over 48 comparisons
(24 times × 2 exposure modes), worst 29.5 dB.** The worst cases are dark
cinematic frames at high EV where the uniform ambient fill is the whole image.
Direct beam, glass transmittance and window area light are computed *exactly*,
so the lit patch — the part that matters — is not approximated at all.

Controls: continuous 00:00–24:00 slider (1-minute steps), play/pause, 0.5–4×
speed, sun-only vs sun+moon, fixed vs cinematic exposure, glass-design selector,
and a render-mode selector (physical live / learned / SDXL). Resolution drops
to half while dragging and refines on release. If WebGL2 is unavailable the
page falls back to hourly baked physical frames and says so.

**Latency is always stated in the UI.** In the two cached modes the page shows
which time the frame was generated for and how far that is from the slider —
it never implies the slider is running diffusion. Verified verbatim in-browser:
*"SDXL + ControlNet (cached keyframes) — cached frame for 13:00, shown while
the slider reads 13:07 (7 min away)."*

### 3.1 In-browser verification

Run in headless Chromium at 1440×810. **Zero console errors**; the shader
compiles and the page renders at every time of day; the slider, play/pause,
speed, sun-only, exposure toggle, design selector, render-mode selector and the
hide-UI control all behave. The page's own astronomy self-check against the
generated Python reference table reports **max altitude error 4.9×10⁻⁸ degrees
and max relative irradiance error 3.8×10⁻⁹** — the JS port reproduces the
Python model to floating-point precision.

Two defects were found this way that no amount of numerical checking of the
*offline* renderer could have caught, and both are worth recording:

- **The moon was drawn on top of the sun.** The JS hour-angle wrap read
  `((ha + 360 + 180) % 360) - 180`; the extra `+180` exactly cancelled the
  moon's 180° offset, so at 13:00 the viewer reported the moon at 41.6° / 180°
  azimuth — the sun's position. Every night frame in the browser was being lit
  from the wrong direction. The offline renderer was always correct; only the
  port was wrong.
- **The self-check's own reference table was lossy.** It stored values with
  `round(v, 6)`, which flattens the night sky's 4.4×10⁻⁷ to exactly 0.0, so the
  check reported a 4×10⁵ relative error against a reference of zero. Fixed to
  9 significant figures.

The first of these was only visible because the UI prints the moon's altitude
and azimuth. It is an argument for putting the physical state on screen rather
than only the picture.

---

## 4. Gate 4 — does generative refinement help?

Method **B**: SDXL img2img, initialised from the physical render at that exact
time, steered by **one shared, time-invariant structural line guide** (room
corners, window reveal, every lead line in camera space, flagstone joints —
derived from the renderer's own buffers), with the **same latent noise for every
time**, low strength, and a prompt that differs only by a short phrase derived
from the physical lighting state.

Everything that could drift between frames was deliberately removed. This is the
opposite of prompting each hour independently, which would re-imagine the room
every frame.

**1.0 – 1.5 s per 1152×648 frame, 12.0 GiB peak.**

### Strength sweep (4 times each, `reports/gate4_strength_sweep.json`)

| strength | window identity | lighting corr. (Pearson) | **pattern retained (Spearman)** | detail gain | Δ architecture (0–255) |
|---:|---:|---:|---:|---:|---:|
| physical only | 1.000 | 0.491 | 100 % | 1.000 | 0 |
| 0.15 | 0.893 | 0.429 | **91.6 %** | 1.10 | 1.49 |
| 0.22 | 0.874 | 0.399 | **86.6 %** | 1.12 | 1.58 |
| 0.32 | 0.820 | 0.323 | 70.5 % | 1.13 | 1.67 |
| 0.45 | 0.701 | 0.220 | 49.5 % | 1.14 | 1.97 |
| 0.60 | 0.489 | 0.132 | 25.4 % | 1.20 | 3.12 |

Spearman is invariant to any monotone tone change, so it isolates whether the
projected pattern itself survived rather than merely being re-graded. It tracks
Pearson closely — **the loss is real erosion of the projection, not tone
remapping.**

### Findings

1. **Architecture is pinned.** Edge-F1 against the shared guide *rises* slightly
   (0.597 → 0.608). No walls move, no extra windows appear, the window stays in
   place. Frame-to-frame drift on static architecture is unchanged
   (3.89 physical → 3.92 refined) — the shared guide and shared noise work.
2. **The generative contribution at this stage is small.** High-frequency detail
   increases by only **10–13 %** at usable strengths.
3. **It does not improve the integration of coloured projections — it degrades
   them**, monotonically with strength. At strength 0.32 nearly a third of the
   projected pattern is gone.

**Operating point: strength 0.22** — 87 % of the projection retained, window
identity 0.875, +12 % detail.

### Verdict on the research hypothesis

The hypothesis was that conditioning generative appearance on physically
calculated lighting would give more consistent time-dependent illumination, more
detailed glass, better atmosphere, **better integration of coloured projections**
and less temporal drift.

- *Consistency and low drift:* **supported** — but the credit belongs to the
  shared structural guide and shared noise, not to diffusion.
- *More detail / atmosphere:* **weakly supported** (+10–13 % high-frequency energy).
- *Better integration of coloured projections:* **not supported. Refuted.**
  Measured, monotone degradation.

The large generative win in this project is at the **window-design** stage, not
the relighting stage. Said plainly: SDXL invented a beautiful window; it did not
improve the lighting.

---

## 5. Gate 5 — a learned continuous relighter

Method **C**. A 0.85 M-parameter residual U-Net predicting

    refined ≈ physical + f_θ(conditions)

Conditions, all from the physical pipeline: the tone-mapped render (3), the
direct-beam colour map (3), the lit mask (1), surface normals (3), depth (1),
light direction (3), is-moon flag (1), log incident illuminance (1), cinematic
EV (1), light colour (3), and a 4-term time embedding — 24 channels. Output
layer is zero-initialised, so training starts from the identity.

**Train/test split is built to test exactly the thing in question:** 48
SDXL-refined frames at 30-minute steps; training uses the 24 **whole hours**,
testing uses the 24 **half hours strictly between them**. Every test time is
genuinely unseen and genuinely intermediate.

3 000 steps on 256² crops, batch 8, AdamW, cosine schedule — **62 s of training,
5.7 GiB.**

| | L1 vs SDXL target | PSNR vs SDXL target |
|---|---|---|
| physical only | 0.0147 | 26.48 dB |
| learned, **train** (seen hours) | 0.0076 (−48.4 %) | 31.90 dB (**+5.43 dB**) |
| learned, **test** (UNSEEN half hours) | 0.0078 (−46.9 %) | 31.64 dB (**+5.15 dB**) |

**The generalisation gap is 0.26 dB.** The model is not memorising keyframes; it
is responding to the lighting conditions continuously.

**26 ms per 1152×648 frame versus ~1 500 ms for SDXL img2img — 58× faster**,
and continuous in *t* where SDXL can only ever be sampled at times chosen in
advance.

Qualitatively (`reports/gate5_unseen_times.png`) the learned frames reproduce
SDXL's colour grading, contrast and glass saturation at times it never saw.

**This is the one place where a learned model clearly earned its keep** — not by
making better pictures than SDXL, but by making SDXL's output *continuous and
real-time*. It is a distillation result, and it is reported as one.

Limitations: trained on the cinematic exposure and on one design only; it
reproduces the refinement, so it inherits the refinement's erosion of the
projected pattern; it cannot extrapolate to lighting states outside the training
distribution (other dates, other orientations).

---

## 6. Controlled comparison

| | A — physical only | B — + SDXL/ControlNet | C — learned relighter |
|---|---|---|---|
| Projection fidelity (Spearman retained) | **100 %** | 86.6 % @ s=0.22 | inherits B |
| Window identity | **1.000** | 0.874 | inherits B |
| High-frequency detail | 1.00 | **1.12** | ≈ B |
| Continuous in *t* | **yes** | no (keyframes only) | **yes** |
| Latency / frame | 90–120 ms | ~1 500 ms | **26 ms** |
| Architecture drift | 3.89 | 3.92 | — |

**A is the trustworthy baseline and remains the viewer's default.** B adds
modest surface richness at a measured cost to the physics. C makes B continuous
and real-time at essentially no accuracy cost relative to B.

---

## 7. Performance

| | |
|---|---|
| SDXL + ControlNet, 768×1152 window | 4.1 s, **12.4 GiB** |
| SDXL img2img refinement, 1152×648 | 1.0–1.5 s, **12.0 GiB** |
| Physical renderer, 1280×720 | 0.09–0.12 s, **1.3 GiB** |
| Learned relighter, 1152×648 | **26 ms**, 5.7 GiB (training peak) |
| Relighter training | 62 s, 3 000 steps |
| Browser preview | real-time WebGL2, half-res while dragging |
| Full 24 h video, 720 frames × 2 exposures | 96 s |

All within the single ~20 GiB GPU.

---

## 8. Known limitations

1. **The browser viewer has not been opened in a browser.** `pip install` is
   blocked in this environment, so no headless browser could be installed and
   the artifact emulator is unavailable here. Its *physics* is verified
   numerically against the offline renderer (64.4 dB mean PSNR) using the same
   code path, and the GLSL was reviewed by hand, but **no human or machine has
   yet looked at the rendered page.** A no-WebGL baked-frame fallback is in place.
2. The viewer's area light uses stratum centres where the offline renderer
   jitters; the difference is below the ambient-approximation error.
3. The moon is an idealised full moon on the ecliptic. Other phases, and the
   moon's real inclination, are not modelled.
4. A single clear-sky model. No clouds, no overcast, no weather.
5. One room orientation and one date are baked into the shipped asset; the code
   is parameterised for others but they have not been validated.
6. The learned relighter is trained for the cinematic exposure and one design.
7. Interreflection is 4 bounces of diffuse patch radiosity on a convex box; no
   specular interreflection, and the flagstone gloss does not bounce.
8. Centroid verification is biased by frustum clipping (see §2.4).

## 9. Reproduce

```bash
conda activate creativegen
export HF_HOME=/root/CreativeGen/checkpoints/hf
cd /root/CreativeGen/livinglight

python src/window_cartoon.py                 # structure, before generation
python src/generate_glass.py                 # 27 SDXL candidates + scoring
python src/glass_asset.py                    # calibrated transmittance
python src/verify_lighting.py                # Gate 2 checks
python src/render.py --mode cinematic --times 8.5 13.0 17.75 1.0
python src/export_viewer_data.py             # viewer constants (from scene.py)
python src/verify_viewer.py                  # preview fidelity
python src/cycle.py                          # video + fallback frames
python src/refine_sdxl.py --sweep-step 0.5 --strength 0.22 --tag dataset
python src/rescore_gate4.py                  # rank-correlation re-scoring
python src/relighter.py --steps 3000         # Gate 5
python src/bake_viewer_modes.py
python src/make_figures.py
```
