# KAIST Living Light: what we changed

This repository is a modified copy of [Living Light](https://github.com/kemelbaymariyam/living-light), a vaulted chapel lit only through one stained-glass window. Its sun and moon follow real astronomy. It has an offline PyTorch renderer and a live WebGL viewer.

We moved the chapel to KAIST and made its stained-glass window with SDXL from text alone. The chapel is painted by SDXL (frescoes, vault, floor, stone, altar cloths) around code-built geometry: a carved stone frame, an altar, candlesticks and wall sconces. We also added light shafts, candles and night vision.

The chapel, light transport, sun/moon model and viewer are the original project's work. This file lists only what we changed. For how the original works, see [ideation/README.md](ideation/README.md) and [ideation/reports_v2/TECHNICAL_REPORT_V2.md](ideation/reports_v2/TECHNICAL_REPORT_V2.md).

| Morning (08:30, Feb 1, 2026) | Midday (12:30) |
|---|---|
| ![sunrise](reports/kaist/feb01_0830_morning.jpg) | ![noon](reports/kaist/feb01_1230_midday.jpg) |
| **Evening prayer, candles lit (18:30)** | **Full-moon night (00:30)** |
| ![evening](reports/kaist/feb01_1830_evening.jpg) | ![moon](reports/kaist/feb01_0030_fullmoon.jpg) |

**Film (24 h in 24 s from 08:00, 1920 × 1080, 60 fps, H.264):** [cinematic exposure](media/church_s3_feb01_24h_cinematic.mp4) · [with clock](media/church_s3_feb01_24h_cinematic_clock.mp4) · [fixed exposure](media/church_s3_feb01_24h_fixed.mp4) · with music: [cinematic](media/church_s3_feb01_24h_cinematic_music.mp4), [with clock](media/church_s3_feb01_24h_cinematic_clock_music.mp4), [fixed](media/church_s3_feb01_24h_fixed_music.mp4) · [contact sheet](reports/kaist/film_contact_sheet.jpg)

## Open the demo

```bash
xdg-open viewer2/index.html        # or open the file in any browser; no server, no build step
```

The time slider drives a live ray trace in a WebGL2 shader. The date menu opens on **Feb 1, 2026**, a full-moon day (see section 4). The March equinox and both solstices are kept for comparison.

## CreativeGen rules: what makes each part

| Part | Made by | Inputs |
|---|---|---|
| Window paintings | **SDXL base 1.0** from noise | A text prompt only. No photo, no edge map, no ControlNet. |
| Window detail passes (×2, ×4) | **SDXL base** SDEdit + the **team ControlNet** | The window's own SDXL painting and the Canny edges of that same painting: our own output, fed back. |
| Wall frescoes, vault, floor, stone, bronze, altar cloths | **SDXL base** from noise | Text prompts only. |
| Lead lines, border band, crop to the arch | Classical image processing (NumPy, SciPy, OpenCV) | The SDXL painting. |
| Chapel, carved frame, altar, candlesticks, sconces | Code (geometry) | None. No image model, no image input. |
| Light, rays, glow, candle flames, moon, night vision | The renderer (physics) | Real sun and moon positions. |

- Allowed models only: `stabilityai/stable-diffusion-xl-base-1.0` (CreativeML Open RAIL++-M) and the team line/sketch ControlNet: <https://github.com/selim-hk/sdxl-line-sketch-controlnet> (the original release: checkpoint `step-003459`, commit `f198951`; the updated release is trained on the same data). The ControlNet is trained on Open Images (CC BY 2.0) and is not vendored here. It is used only in the window's two detail passes.
- No fine-tuning, no LoRA, no textual inversion.
- **No photo is used anywhere.** An earlier version guided the window with the Canny edges of a stained-glass photo (see "Earlier version" at the end). It is no longer part of the result.
- No manual compositing. Every image is either an SDXL output or a render; all crops, masks and edge maps are computed by code.

### Use of Claude Code

The team decided the scene design and confirmed it in review:
- which objects the chapel holds: the carved window frame, the altar, candlesticks on the step, candle sconces on the walls;
- roughly where they stand and how large they are;
- the date and the look of the light.

Claude Code (an LLM coding assistant) implemented it:
- the SDF geometry;
- the renderer and viewer changes;
- the generation and asset scripts.

It proposed options and exact parameters, and the team accepted or rejected each one; for example, a red sanctuary lamp it suggested was removed. It also drafted the SDXL text prompts, and the team picked among the generated images. No image, texture or mesh was produced by an LLM; the layout's exact numbers were proposed by Claude Code and confirmed by the team.

## Summary of changes

| Area | Original | KAIST version |
|---|---|---|
| Site | Chartres, France; March equinox | **KAIST, Daejeon** (36.3721 N, 127.3604 E, KST); **Feb 1, 2026** (full moon) by default |
| Window | Procedural lead cartoon → SDXL + team ControlNet | **A window from text alone** (SDXL base, *church seed 3*), detailed ×4 with the ControlNet on its own edges |
| Lead came | Cells authored before generation | The painting's own dark lines (lead and painted detail) become opaque |
| Window shape | Lancet, 3.40 m wide | **Round arch, 2.115 × 4.70 m**: the painting is cropped so its own painted arch fills the opening |
| Frame round the window | Flat 0.26 m band | **Carved 3D frame** (raised band, roll moulding, hood moulding) that laps 1.8 cm over the glass; a leaded **blue border band** in the glass |
| Walls, vault | Plain albedo | **SDXL frescoes**: a seamless strip round all four walls, and a starry vault mapped along its curve |
| Floor, stone details | Plain albedo with drawn joints | **SDXL limestone**; drawn joints (voussoirs, courses) on the dressed stone |
| Furnishings | None | Altar with an SDXL crimson frontal and linen top, two bronze candlesticks on the step, six bronze wall sconces |
| Light in the air | Not visible | **Light shafts**, lighter and wispy; the **glass's diffused glow**; **night vision** (moonlit blue) |
| Candles | None | Lit for evening prayer: point lights with shadows, bounce light, a halo in the smoke, visible flames |
| Camera | Eye (0.80, 1.58, 8.70) | Eye 0.9 m further back and tilted up about 6°, so the whole arched head is in view |
| Indirect light | 1/r² point-to-patch gather | **Disc form factor** (removes bright dots on the pilasters) |
| Window texture | Capped at 1536 px; each pixel is either glass or lead | **2048 px wide**, mip-mapped, with anti-aliased glass/lead edges in both renderers |
| Speed | Constant SDF boxes built per call | Cached and batched: about 6× faster SDF evaluation |

## 1. The window

The window is made by `tools/window/kaist_glass.py` (`gen-text`, `own-guide`, `hires`, `texture`; its samplers are in `tools/window/glass_sampler.py`) and `tools/window/kaist_light_asset.py` (builds the glass asset).

### 1.1 Generation from text (`kaist_glass.py gen-text`)

SDXL base from pure noise with a text prompt. The ControlNet scale is 0, so it has no effect. 704 × 1408, 30 steps, CFG 6.5, four seeds. The team picked **church, seed 3**: a gothic church window with the Madonna in golden rays.

  > a gothic church window: saints and angels in flowing robes under arches, a dove and rays of light, deep ruby red, cobalt blue, emerald green and gold glass, front view of one single tall stained glass window with a round arched top, the window fills the whole image, heavy black lead came between every piece of glass, backlit by bright daylight, luminous jewel-toned glass, flat and symmetrical, intricate, masterpiece, sharp detail

### 1.2 Detail (`kaist_glass.py hires --guide <own edges>`, run twice)

Each pass:
1. Lanczos ×2 with unsharp masking.
2. One joint SDEdit pass over overlapping 1024-pixel windows (MultiDiffusion-style).
3. The team ControlNet holds the lines. Its condition is the **Canny edges of the window's own SDXL painting** (thresholds 100/200, specks under 30 px removed), so no photo is involved. A low-pass colour lock keeps each pane's colour.
4. The prompt asks for painted grisaille on faces, hands and drapery.

| Pass | Strength | ControlNet scale | Output size |
|---|---|---|---|
| ×2 | 0.50 | 0.8 | 1408 × 2816 |
| ×4 | 0.45 | 0.8 | 2816 × 5632 |

### 1.3 Fitting the painting to the opening

The opening is a semicircle on a rectangle. Each painting has its own painted arch, and cropping it badly leaves a dead band at the top.

The plain deep-blue band between the painted inner arch and the outer arch is detected (blue-dominant, low texture), and the largest semicircle that stays clear of it is found by search. Crop (248, 522, 2548, 5632), w/h = 0.45: a 2.115 × 4.70 m opening.

### 1.4 Glass asset (`kaist_light_asset.py --lead paint --crop ...`)

The script writes `outputs/v2/glass/<design>/{glass_rgba.png, glass_surface.png, palette.json}` and `chosen.json`.

- **Texture:** 2048 px wide.
- **Lead and paint:** the painting's own dark lines are its lead and painted grisaille.
  - At or below sRGB luminance 22 the glass is opaque; at or above 58 it is clear glass, with a smoothstep between.
  - This is measured on the full-resolution painting and area-averaged down, so the edges are anti-aliased.
- **Border:** a 12 px border came all round, a 30 px **band of the window's own deepest blue**, an inner came, and cross cames every ~170 px. This is how a glazier finishes a window, and it hides any ragged edge of the painting.
- **Transmittance:** v2's physical split. Chromaticity comes from the painting; density from saturation (0.88 for pale to 0.42 for deep), × 0.916 for two air/glass interfaces, × the painting's fine mottle.
- **Surface:** wavy-glass normals from the fine luminance relief; scatter 0.25–0.60; the aperture is a round arch.

For the viewer, `export2.py` copies `glass_rgba_web.png` and `glass_surface_web.png`. Here these are plain copies of the full-size files.

## 2. Site, window shape and frame

| File | Change |
|---|---|
| `src/sunsky.py` | `SITE` = KAIST, Daejeon, KST, date 2026-02-01. Sun and moon models unchanged: the moon is the original idealised full moon opposite the sun, which is why the default date is a real full moon (exact 2026-02-02 07:09 KST). |
| `src/v2/export2.py` | Feb 1, 2026 added as the first (default) date; date notes rewritten for KAIST. Exports `tex_gain` for the viewer. |
| `src/v2/cycle2.py` | `--date fullmoon`, `--no-candles`; the design's own chapel setting (`scene2.for_design`); night-vision grade. |
| `src/v2/scene2.py` | `win_w = 2.115`, `win_h = 4.70`, `win_shape = "round"`, frame, furnishings, camera, `for_design`. |
| `src/v2/sdf2.py`, `viewer2/shader.js` | Round-arch branch in `lancet2d`, the original kept as the `"lancet"` shape. `frame_sdf` / `frameSDF`. |

**The carved frame** (`frame = True`) replaces the original flat band (`surround_w`). It is a moulding profile swept round the opening: the profile is evaluated at (exact distance to the opening's outline, depth into the room), so it follows the jambs, the arch and the sill without seams. The frame is solid geometry, so the sphere tracer, normals, ambient occlusion and shadows all see it.

| Part | Size |
|---|---|
| Band | 0.34 m wide, standing 0.14 m proud, edges rounded 0.04 m |
| Roll moulding | radius 0.085 m, on the inner edge |
| Hood (drip) moulding | radius 0.045 m, over the arch only; it stops just below the arch's springing line |
| Rebate | the stone laps 1.8 cm over the glass edge (`frame_rebate`), so the glass sits in a groove; most of the border came is hidden and the stone meets the blue border band |

Set `frame = False` to get the original flat band back.

**Window size and camera.** An earlier, taller window (5.10 m) put the frame's head 13 cm under the vault's apex, and the original camera's view stopped at 5.6 m on the window wall, so the arch was cut off. The window is now 4.70 m tall, so the frame tops out at 5.87 m with about half a metre of lunette above. The camera eye moved from z = 8.70 to 9.60 m and tilts up about 6°: the view now reaches 6.6 m on the window wall, and the floor stays in frame up to 3.8 m from the wall, as before.

![frame close-up](reports/kaist/frame_closeup.jpg)

## 3. Painted chapel

### 3.1 Textures

All textures come from `tools/window/kaist_glass.py texture --names ...`: SDXL base from noise with a text prompt, one joint MultiDiffusion pass (windows of up to 128 latents at stride 96; a texture smaller than that is one window), 30 steps, CFG 6.0. They are stored in `assets/chapel/`, with viewer copies in `viewer2/`.

| File | Size | Seed | Content |
|---|---|---|---|
| `tex_fresco.jpg` | 12288 × 1024, circular | 7 | Faded medieval fresco: saints, crosses, flowering plants, painted arcades, red and blue bands. One strip runs round all four walls below the springing with no seam. The viewer copy is 8192 × 683 to stay within WebGL texture limits. |
| `tex_vault.jpg` | 2048 × 1536 | 3 | Ultramarine sky with gilded stars and red-and-gold borders |
| `tex_floor.jpg` | 1152 × 2048 | 3 | Worn limestone flags seen from above |
| `tex_stone.jpg` | 1024 × 1024 | 3 | Smooth dressed limestone with no joints |
| `tex_bronze.jpg` | 1024 × 1024 | 3 | Aged bronze with dark patina: candlesticks and sconces |
| `tex_altar_frontal.jpg` | 1024 × 640 | 2 | Crimson velvet frontal with one gold-embroidered cross (one MultiDiffusion tile; a wider version made of two overlapping tiles painted two crosses) |
| `tex_altar_linen.jpg` | 1024 × 512 | 3 | White linen with a lace edge: the altar top |

`assets/chapel/tex_gain.json` scales each texture so its mean linear luminance matches the albedo the renderer was calibrated for. For example, the fresco's mean is 0.50 and the stone's is 0.533, which is the original `albedo_stone`. `tex_wall.jpg` (rubble stone) is an earlier version that is no longer used.

### 3.2 Furnishings

All furnishings are code geometry in both SDFs (`sdf2.detail_parts`, `sdf2.candle_parts`, `shader.js detailParts`, `candleParts`). Every visible surface on them is an SDXL painting from the table above.

- **Altar:** a stone body 1.50 × 0.86 × 0.62 m under a 6 cm overhanging mensa. The crimson frontal is mapped on its front face, the linen on its top, stone on the rest.
- **Step candlesticks:** two, either side of the window, in bronze.
- **Wall sconces:** six bronze sconces, one on the front face of each pilaster. Each flame stands 30 cm out from the stone; nearer, the stone blew out and the soft-shadow test printed rings at grazing angles.
- **Removed:** a red sanctuary lamp was tried and taken out (`lamp = False`).

### 3.3 Mapping

The mapping is implemented in `render2._apply_chapel_textures` and mirrored in `shader.js albedoAt`.

- **Walls:** perimeter coordinate round the room (left wall → back wall → right wall → window wall), so the fresco never repeats and meets itself only at a corner.
- **Vault:** by arc length along its pointed curve, not across the nave's width, which smeared the painting into streaks near the springing. Both lunettes (the curved end walls above the springing) continue the same starry painting.
- **Dressed stone** (frame, pilasters, string course, step):
  - the stone texture at metric scale, with joints drawn geometrically: 9 wedge-shaped voussoirs round the arch (an odd number, so there is a keystone), 8 courses up each jamb, a one-piece sill, courses on the pilasters, and blocks on the string course and step;
  - every block gets a ±7 % tint.
  - In Python the stone texture is pre-blurred, because the renderer has no mip-maps.

## 4. Light shafts and night

### 4.1 When rays appear

A ray is visible only if all of the following hold:

- the sun or moon is above the horizon;
- it is in the southern sky, so its light clears the 0.6 m deep opening. The further it stands to the side or the higher it is, the less of the window it shines through;
- its direct light is strong compared with the light already in the room;
- the air holds something to scatter it.

No rays appear in twilight (the sky gives a glow, not a beam), when the sun or moon is behind the window wall, or around new moon.

**One date shows everything: Feb 1, 2026.** For a south window at 36.4° N, golden low-sun rays (winter) and a low, long-throwing full moon (summer) exclude each other: the full moon stands opposite the sun. Measured over the 13 real full moons of 2026 (PyEphem) for the final 2.115 × 4.70 m opening, Feb 1–2 is the only one with all three:

- **Low winter sun all day:** 07:45–17:45, 37° at noon, up to 89 % of the window clear.
- **Golden rays toward the side walls:** at dawn and dusk.
- **A full moon through the glass:** from 22:00 to 03:15, about 71° high, up to 61 % clear.

Because the original moon model is an idealised full moon every night, choosing a real full-moon date also keeps the night honest.

### 4.2 Scattering

`render2.light_shafts` and `shader.js shafts` compute single scattering along each camera ray, up to the first surface or the glass.

- **Beam at each step:** the light that crossed the glass at z = 0 and cleared the outer face of the reveal. This is the same test as the light pools on the floor, so every pane draws its own coloured shaft and the lead lines show as streaks.
- **Phase function:** Henyey–Greenstein with g = 0.45. Dust scatters forward, so a beam coming toward the camera glows and one seen side-on stays faint.
- **Haze = dust + candle smoke** (`render2.haze_k`):
  - **Dust:** 0.026 per metre, the same at every hour.
  - **Smoke:** up to 0.16 per metre more, weighted by `1 − smoothstep(−2°, 24°, sun altitude)`.
  - **Uneven air:** the haze is multiplied by a smoke-density field: two octaves of value noise (0.9 m and 0.45 m), `exp(3 (n − 0.5))` normalised to mean 1, drifting slowly upward through the day. The rays break into wisps instead of even bars.
  - **Beam spread:** each step looks back along a slightly different direction within 0.02 rad (the glass scatters the beam), so shaft edges soften with distance. The directions are one fixed set for every pixel; per-pixel random directions sparkled as grain.
  - The shafts read a blurred level of the glass texture (pieces of about 1.5 cm); the full detail made neighbouring pixels sparkle.
  - This is a stated scene choice, not optics. The chapel's candles are lit in the late afternoon as the sun sinks below about 24°, burn through the night, and are put out in the morning once the sun is about 24° up again (about 10:00 in February).
  - With dust alone, only the midday beam shows, because it comes toward the camera. The dawn and dusk beams cross sideways to the side walls and are seen side-on, and the 70°-high moonbeam drops steeply. The smoke is what makes those visible.
  - No extinction is modelled, so denser air brightens only the space the beams pass through and does not fog the room.
- **Sampling:** 64 jittered steps with white-noise jitter in both renderers (24 at low quality in the viewer). Offline adds a 3 × 3 blur.

### 4.3 Light spreading in every direction

Sun and moon light arrive in parallel, so at any moment all their beams go one way. That direction swings through the day: toward the left wall in the morning, toward the camera at midday, toward the right wall in the afternoon. Light leaves the window in every direction in two cases, both modelled.

- **The glass's diffused light** (`render2.glow_cells`, `shader.js shafts`): antique glass scatters about 38 % of the beam, and the sky behind the window is a broad source too. That light leaves the glass every way at once.
  - The window is split into a 4 × 8 grid of patches. Each has its own area and mean colour, taken from the glass asset.
  - Each patch shines as a Lambertian source: illuminance on the glass (the same as for the window's area light) × its transmittance / π.
  - Its glow in the air is single scattering marched along the camera ray: offline at half resolution with 21 steps, in the viewer with 16 steps.
  - The glow is strongest when there is smoke: at dawn, dusk and night it spreads round the window like a fan, with the sharp coloured rays inside it.
  - An earlier shortcut that treated the whole window as one disc at its centre put a bright blob over the glass; sampling the patches removes it.
- **Candles** (section 4.5): a flame shines in all directions.

### 4.4 Night vision

Moonlight is sunlight reflected by a slightly reddish moon. It looks blue-white because at night the eye switches to the rods, which are most sensitive to blue-green and blind to colour (the Purkinje shift). `render2.scotopic` and `shader.js scotopic` model this in the tone mapper:

- **Rod luminance** from CIE XYZ: 0.36169 Z + 1.18214 Y − 0.36633 X, shown moonlit blue (tint 0.50 / 0.72 / 1.35, normalised to unit luminance).
- The night exposure cap is raised from +16 to +21 EV (`render2.EV_MAX`, and `app.js`). From about 03:30 the moon has moved west, out of the south window, and only moonlit sky reaches the glass (0.01–0.02 lux, against 0.14 lux at 01:00). The darkest moment is about 06:30, when the moon is setting and dawn has not begun; the camera needs nearly +20 EV there. With the old cap the room went black before dawn. Hours where the moon shines in are unchanged (about +16 EV).
- **Strength:** `0.9 · smoothstep(−2°, −12°, sun altitude)`.
- **Bright pixels keep their colour:** the effect fades out between exposed luminance 0.03 and 0.30, so the window stays in cone vision while the room, the moon's light pool and the moonbeam turn blue-white.

### 4.5 Candles

Two candlesticks stand on the sanctuary step either side of the window (`scene2.candles`, `candle_x = 1.80`, `candle_z = 0.55`), and six wall sconces on the pilasters (0.6 cd each). They are real geometry in both SDFs (`sdf2.candle_parts`, `shader.js candleParts`): foot, stem with two knops, drip pan, and a wax candle. They use material ids 5 (bronze, albedo 0.16 / 0.11 / 0.06) and 6 (wax, 0.78 / 0.74 / 0.64).

- **Schedule** (`render2.candles_on`, `app.js candlesOn`): the candles burn for evening prayer only (16:45–21:30). They are lit in daylight, so lighting them is not a visible jump, and put out over 45 minutes on a logarithmic curve with eased ends (12 stops, `CANDLE_FADE_H`). From then until dawn the chapel belongs to the full moon, which shines through the glass 22:00–03:15, so the moonlit night runs straight into dawn. (Morning candles were dropped: lit in the dark before dawn, the first flame is about 1000× the moonlit sky inside the room, a jump no ramp can hide.)
- **Light:** each flame is a point source of 1.5 cd (a thick church candle; 1 cd gives 1 lux at 1 m). Its colour is about 1850 K, normalised to unit luminance, with a slight flicker in the film.
  - Inverse-square direct light, with soft shadows marched to the flame (`soft_shadow` with `tmax` = distance − 6 cm), on the pixels and on the radiosity patches, so the candles also give warm bounce light.
  - The viewer adds the candles' flux to its ambient term with the same calibration as the window.
- **Halo:** each flame lights the smoke around it (inverse square, the same phase function), in the shafts pass.
- **Flame:** a small teardrop, 1.3 × 4 cm, of about 12,000 cd/m². It is widened to at least 0.7 pixel and energy-normalised, so it never aliases.
- **Exposure:** a lit candle inside the room gives about 1000× the light of the full moon, and a camera or the eye adapts to it. `render2.cinematic_ev` (and `app.js`) therefore meters every flame as well. Their flux is expressed as the window illuminance that would put the same flux into the room through glass of transmittance 0.5. With the candles lit, the night exposure drops from about +16 EV to about +10 EV.
- **Viewer:** the two step candles cast soft shadows; the sconces light unshadowed, to keep the browser fast. Offline, every light has shadows, started 3 cm off the surface with a tight penumbra, and no light is closer than 20 cm in the falloff.

Turn the shafts off with `cfg={"shafts": False}` in `render2.render`, or `shaftSteps: 0` in the viewer. Turn the candles off with `candles = False` in `scene2`.

## 5. Other fixes

- **Window resolution and anti-aliasing.** At 1024 px, with the lead drawn from scaled-up skeleton pixels and a hard per-pixel choice between glass and lead, the lead lines showed as stair-steps.
  - The texture is now 2048 px wide and the lead edges are anti-aliased (section 1.4).
  - `render2.Glass2.sample_lod` adds a mip pyramid (2 × 2 area averages; the transmittance is premultiplied by coverage, so averaging it is correct). What the camera sees is sampled trilinearly at `log2(texels per pixel) − 1`, one level sharper than the footprint, as a GPU LOD bias.
  - Each window pixel is shaded as glass and as lead (albedo 0.085) and blended by the glass coverage, in `render2.render` and in `shader.js`.
  - The viewer mip-maps the glass and surface textures. The camera's lookups use `texture(..., -1.0)` in uniform control flow, and light-transport lookups use `textureLod(..., 0.0)`.

- **Indirect light** (`render2.render`): the pixel-to-patch gather used `cos·cos·A / (π r²)`. This diverges for pixels a few centimetres from a patch centre, and printed rows of bright dots on the pilaster sides next to the wall patches. It now uses the disc form factor `cos·cos·A / (π r² + A)`.
- **Viewer textures** (`viewer2/gl.js`): chapel textures are mip-mapped and anisotropically filtered (up to 8×). Without this, walls seen at a grazing angle alias into streaks.

## 6. Checking the viewer without a browser

`tools/viewer_headless.py` fills the `viewer2/shader.js` template from `viewer2/scene_data.js` exactly as the page does. It compiles the shader as desktop GLSL 3.30 and renders it with moderngl on a headless EGL context, using the uniforms from `gl.js` and Python `sunsky` for the sky state. Use it to compare the viewer against `render2`:

```bash
pip install moderngl
python tools/viewer_headless.py out/ 8.5 12.5 17.0 0.5        # Feb 1, 2026 (default)
python tools/viewer_headless.py out/ 12.5 --date winter        # December solstice
```

## Reproduce

Setup: Python 3.12 (what we used) and one GPU with about 20 GB of memory. The renderer needs only `torch`, `numpy`, `scipy`, `opencv-python-headless` and `pillow`.

```bash
pip install -r requirements.txt
export HF_HOME=~/.cache/huggingface                       # stabilityai/stable-diffusion-xl-base-1.0 is downloaded here
# the team ControlNet is in controlnet/ (release f198951, weights included); no download needed
```

**A. The results, from the committed window and paintings** (no generative model needed):

```bash
python tools/window/restore_glass_asset.py                 # the final window -> outputs/v2/glass/church_s3/
python src/v2/render2.py --design church_s3 --times 8.5 12.5 18.5 0.5 --width 1920   # the stills in reports/kaist/
python src/v2/cycle2.py  --design church_s3 --date fullmoon --seconds 24 --fps 60 --width 1920 --hud none --crf 14 --start 8 --ev-smooth 8   # the 24-hour film
xdg-open viewer2/index.html                                # the live viewer (already exported)
```

The stills match `reports/kaist/feb01_*.jpg`. They render in about 45 s; the 60 fps film takes about two hours on one A100.

**B. Regenerating the window and the paintings with SDXL and the team ControlNet**, self-contained: see [`tools/window/README.md`](tools/window/README.md) (`sdxl_window.py`).

**C. Why the ControlNet is needed:** `python tools/window/controlnet_ablation.py` (results in [`reports/kaist/controlnet_ablation.md`](reports/kaist/controlnet_ablation.md)).

**Fig. 2 (the team ControlNet on a code-drawn line drawing, anime prompt, seed 190):** `python tools/window/fig2_house.py` (the committed image is [`controlnet/examples/house-sketch-anime-seed190.png`](controlnet/examples/house-sketch-anime-seed190.png)).

**D. The poster and write-up:** see [`submission/README.md`](submission/README.md).

The commands below are the runs that made the committed window and paintings. `tools/window/kaist_glass.py` and its samplers (`tools/window/glass_sampler.py`) are in this repository and load only SDXL Base 1.0 (pinned revision, SHA-256 checked; `python tools/window/glass_sampler.py --download` fetches it) and the team ControlNet in `controlnet/` (release f198951, the same weights that made the window). The sampler runs deterministically: on our A100 slice, `gen-text --seeds 3` gives the committed seed-3 window pixel for pixel, and the first detail pass with the ControlNet gives the committed x2 image.

```bash
# 1. the window from text (seed 3 was picked from seeds 1-4)
python tools/window/kaist_glass.py gen-text --themes church --seeds 1 2 3 4
# its own edges as the ControlNet guide (Canny 100/200 of the generated window, specks < 30 px removed)
python tools/window/kaist_glass.py own-guide outputs/kaist-glass/text/church-s3.png
python tools/window/kaist_glass.py hires outputs/kaist-glass/text/church-s3.png --theme church \
       --guide outputs/kaist-glass/text/recolor/church-s3-guide.png --strength 0.5
python tools/window/kaist_glass.py hires outputs/kaist-glass/text/church-s3-x2.png --theme church \
       --guide outputs/kaist-glass/text/recolor/church-s3-guide.png --strength 0.45 \
       --out outputs/kaist-glass/text/church-s3-x4.png
python tools/window/kaist_light_asset.py --project . --lead paint \
       --art outputs/kaist-glass/text/church-s3-x4.png --design church_s3 --crop 248,522,2548,5632

# 2. chapel paintings; copy tex-<name>.jpg to assets/chapel/tex_<name>.jpg
python tools/window/kaist_glass.py texture --names chapel_vault chapel_floor
python tools/window/kaist_glass.py texture --names chapel_fresco --seed 7
python tools/window/kaist_glass.py texture --names chapel_stone altar_linen bronze --seed 3
python tools/window/kaist_glass.py texture --names altar_frontal --seed 2

# 3. this repository
cp outputs/v2/glass/church_s3/glass_rgba.png    outputs/v2/glass/church_s3/glass_rgba_web.png
cp outputs/v2/glass/church_s3/glass_surface.png outputs/v2/glass/church_s3/glass_surface_web.png
python src/v2/export2.py                                                    # viewer data + textures
python src/v2/render2.py --design church_s3 --times 8.5 12.5 18.5 0.5 --width 1920
python src/v2/cycle2.py  --design church_s3 --date fullmoon --seconds 24 --fps 60 --width 1920 --hud none --crf 14 --start 8 --ev-smooth 8
python tools/film_clock.py outputs/v2/video/church_s3_v2_fullmoon_cinematic.mp4 media/church_s3_feb01_24h_cinematic_clock.mp4 --start 8   # same film with the clock
```

Films are written to `outputs/v2/video/church_s3_v2_fullmoon_{cinematic,fixed}.mp4`. At 1920 px and 60 fps (1440 frames) a 24-hour film takes about two hours on one A100 slice. Films are H.264 (`--crf 14`, near-transparent quality; `--crf 0` falls back to OpenCV's older mp4v writer). The candle flicker runs at 2–4 Hz in the film, so it reads as a flicker, not as frame-to-frame noise.

**Smooth transitions.** The film runs from 08:00 on 1 February to 07:59 on 2 February: day, sunset, evening candles, the moonlit night, dawn, and sunrise, which joins back to the first frame when the film loops. Nothing in it jumps between frames:
- the candles are lit only in daylight and put out over 45 minutes (above);
- the cinematic exposure is smoothed in time (Gaussian, σ = 8 minutes of day, centred so there is no lag; `--ev-smooth`), because the meter reads the light on the glass, which changes quickly when the sun's disc reaches the window, while the room's light changes smoothly;
- the sun's and moon's discs fade in over their first 2° above the horizon instead of 0.6° (`sunsky.HORIZON_FADE_DEG`, hills and low haze), mirrored in `viewer2/sunsky.js`;
- the exposure cap is +21 EV, so the darkest hour before dawn stays readable.

The master film has no text (`--hud none`). `tools/film_clock.py` draws the time of day on the finished frames and re-encodes them (a few minutes, no re-render). `--hud clock` burns the clock in while rendering; `--hud full` adds the original lighting read-out (sun and moon altitude, lux on the glass, exposure). `outputs/` is not committed; the final films are copied to `media/`.

## Earlier version (not part of the result)

Before the windows were made from text, the window was guided by the Canny edges of a stained-glass photo, with lead from a morphology skeleton of that photo (`kaist_glass.py guide/gen`, `glass_lead.py`, `kaist_light_asset.py --lead photo`). That path still works, but it uses a photo at generation time, which the CreativeGen rules do not allow, so the final windows do not use it.

## Credits

- **Living Light** (chapel, PyTorch renderer, sun/moon model, WebGL viewer): the original project by GitHub user kemelbaymariyam.
- **Music** (the `_music` films only): "Gregorian Chant" by Kevin MacLeod (incompetech.com), licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:KevinMacLeod_-_Gregorian_Chant.ogg); a 24 s excerpt, loudness-normalised, with fades. The TA confirmed that licensed music with attribution is allowed as presentation material.
- **Team ControlNet** (trained by our team; architecture, data, training and evaluation in [CONTROLNET.md](CONTROLNET.md)): <https://github.com/selim-hk/sdxl-line-sketch-controlnet>, original release (checkpoint `step-003459`, commit `f198951`), trained on Open Images (CC BY 2.0).
- **KAIST version** (window from text, glass asset, painted chapel, furnishings, carved frame, light shafts, candles, night vision, fixes above): this branch.

Code licence: not chosen yet. See [NOTICE.md](NOTICE.md).
