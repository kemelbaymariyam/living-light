# Living Light

A stained-glass window generated from text by SDXL lights an SDXL-painted chapel for one day: the real sun and full moon
over the KAIST campus on 1 February 2026 are ray-traced through every piece of glass. Team 06, KAIST AIC313 (Fall 2026),
CreativeGen challenge.

> **Submitted version:** the tag [`submitted-2026-12-05`](https://github.com/kemelbaymariyam/living-light/tree/submitted-2026-12-05)
> is the code we submitted on 5 December 2026. Since then the repository was tidied (the base project's history moved
> into [`ideation/`](ideation/)) and the reproduction notes from our submission comment are fixed here: exact package
> versions in `requirements.txt` (Python 3.12), a one-command Fig. 2 (`tools/window/fig2_house.py`), a font fallback for
> the Fig. 3 figure, `kaist_glass.py texture` creating its output folder, and the base project's own sky
> (`src/sunsky_v1.py`) for its experiments, such as the poster's img2img chart. Every result was re-run from this
> repository and matches; no result changed.

![1 February 2026: 08:30 morning, 12:30 midday, 18:30 evening prayer, 00:30 full-moon night](writeup/figures/fig_four.jpg)

**Films** (24 s = 24 hours, 1920×1080, 60 fps, 08:00 to 07:59): [cinematic exposure](media/church_s3_feb01_24h_cinematic_music.mp4) · [with the clock](media/church_s3_feb01_24h_cinematic_clock_music.mp4) · [fixed exposure](media/church_s3_feb01_24h_fixed_music.mp4). **Live viewer:** open `viewer2/index.html` in a browser. Music: “Gregorian Chant” by Kevin MacLeod (incompetech.com), licensed under CC BY 3.0.

## Submission

| What | Where |
|---|---|
| Poster | [`submission/Team_06_poster.pdf`](submission/) (course poster template) |
| Write-up | [`submission/Team_06_writeup.pdf`](submission/); LaTeX source in [`writeup/`](writeup/) |
| What changed for this submission, and how to reproduce it | [`README_KAIST.md`](README_KAIST.md) |
| The team-trained ControlNet: training, data, evaluation, and why it is needed | [`CONTROLNET.md`](CONTROLNET.md) and [`reports/kaist/controlnet_ablation.md`](reports/kaist/controlnet_ablation.md) |
| Window and painting generation, self-contained | [`tools/window/`](tools/window/) |
| Python packages | [`requirements.txt`](requirements.txt) |
| Building the poster and write-up | [`submission/README.md`](submission/README.md) |

Only two generative models are used: `stabilityai/stable-diffusion-xl-base-1.0` and our team-trained line/sketch ControlNet, included in [`controlnet/`](controlnet/): weights, training code and data manifests, an exact copy of the release used (commit `f198951` of <https://github.com/selim-hk/sdxl-line-sketch-controlnet>).

## How the project got here

1. **Ideation: the base project (Living Light v1, v2).** The window's lead lines were drawn procedurally as a cartoon
   (326 glass cells) and SDXL with our ControlNet painted inside them; a ray tracer written from scratch computed the
   light. We also tried repainting each lit frame with SDXL img2img: the more it repaints, the more of the
   projected light pattern it loses, so the light stayed physical. v2 rebuilt the room as a vaulted SDF chapel
   with physical glass optics and a live WebGL2 viewer. Its history is in [`ideation/`](ideation/).
2. **This submission.** The idea was to build the window from existing images (a real stained-glass window as the
   ControlNet's guide), but the rules do not allow existing images as inputs. So SDXL now generates the window from
   text (seed 3 of 4), our ControlNet only follows that painting's own edges while adding ×4 detail, and every chapel
   surface is an SDXL painting. The light is still computed, for the KAIST campus on 1 February 2026.

## What is where

| Folder | What |
|---|---|
| [`tools/window/`](tools/window/) | the window and the chapel paintings: SDXL + the team ControlNet (`kaist_glass.py` regenerates the committed images exactly) |
| [`controlnet/`](controlnet/) | the team ControlNet: weights, training code, data manifests ([`CONTROLNET.md`](CONTROLNET.md)) |
| [`src/v2/`](src/v2/) | the renderer: SDF chapel, glass optics, sun and moon, the stills and the 24-hour film |
| [`viewer2/`](viewer2/) | the live WebGL2 viewer: open `index.html` |
| [`assets/chapel/`](assets/chapel/) | the SDXL chapel paintings |
| [`media/`](media/) | the films |
| [`writeup/`](writeup/), [`submission/`](submission/) | the write-up (LaTeX) and the poster, with the scripts that build them |
| [`reports/kaist/`](reports/kaist/) | measurements and renders of the result |
| [`src/`](src/) | base-project code: `sunsky.py` and `glass_asset.py` are used by `src/v2/`; `refine_sdxl.py` made the img2img baseline on the poster |
| [`ideation/`](ideation/) | the base project's history: v1 viewer, v1 window and its code-drawn cartoon, v1 and v2 reports, an early write-up draft |

## Reproduce

Full steps, commands and seeds: [README_KAIST.md](README_KAIST.md) ("Reproduce"). The shortest path to the results:

```bash
pip install -r requirements.txt
python tools/window/restore_glass_asset.py                                    # the final window -> outputs/
python src/v2/render2.py --design church_s3 --times 8.5 12.5 18.5 0.5 --width 1920   # the four stills (42 s on an A100 slice)
python src/v2/cycle2.py --design church_s3 --date fullmoon --seconds 24 --fps 60 --width 1920 --hud none --crf 14 --start 8 --ev-smooth 8
```

## Licensing

See **[NOTICE.md](NOTICE.md)**. Generated images derive from SDXL Base 1.0, so
CreativeML Open RAIL++-M terms follow them. **A code licence has not been chosen
yet.**
