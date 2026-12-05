# Notices and licensing

## Code

Written for the KAIST AIC313/CS378 CreativeGen Challenge.

**A code licence has not been chosen yet.** Pick one before making this
repository public, otherwise "all rights reserved" applies by default and
nobody may legally reuse it.

## Models

This project uses only models permitted by the assignment:

| | |
|---|---|
| `stabilityai/stable-diffusion-xl-base-1.0` | CreativeML Open RAIL++-M |
| team-trained line/sketch ControlNet | <https://github.com/selim-hk/sdxl-line-sketch-controlnet> — included in this repository as `controlnet/` (an exact copy of commit `f198951`, the release used: weights, training code, data manifests); trained by our team on Open Images photos (CC BY 2.0) with Localized Narratives captions (CC BY 4.0); see [CONTROLNET.md](CONTROLNET.md) |

`Manojb/stable-diffusion-2-base` was permitted but is not used.

**No pretrained relighting checkpoint** (IC-Light, Neural Gaffer or similar)
was downloaded, used, fine-tuned from, or distilled from. All relighting in
this project is either ray-traced from first principles or learned from
SDXL outputs produced here.

## Generated images

`ideation/window_v1/window_sdxl_artwork.png`, the glass assets derived from it, and every
render in `outputs/` derive from SDXL Base 1.0, so the **CreativeML Open
RAIL++-M** use restrictions follow them.

`ideation/window_v1/window_cartoon.png`, `ideation/window_v1/window_controlnet_guide.png` and
`ideation/window_v1/window_cells.json` are procedurally authored by `src/window_cartoon.py`
and contain no model output.

## Generated images in this repository

`viewer2/glass_church_s3.png`, `viewer2/surf_church_s3.png`, `assets/chapel/` and `reports/kaist/` derive from SDXL Base 1.0
(with the team ControlNet for the window), so the CreativeML Open RAIL++-M use restrictions apply to them too.

## Third-party code

None vendored. Dependencies (torch, diffusers, transformers, opencv, numpy,
scipy, scikit-image) are installed from their own distributions under their own
licences.
