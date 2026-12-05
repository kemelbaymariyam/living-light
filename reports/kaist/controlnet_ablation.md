# Does the window need the team ControlNet? An ablation

**Script:** `python tools/window/controlnet_ablation.py`. It takes about 4 minutes on one A100. The numbers are in `metrics.json` and the figure is `fig_controlnet_ablation.jpg`.

## Setup

One window, generated from text with `tools/window/sdxl_window.py` (seed 3), detailed three ways:

| | What it is |
|---|---|
| **A** | SDXL's 704 × 1408 painting, upscaled ×4 with Lanczos. No new detail. |
| **B** | The two detail passes: Lanczos ×2 + one joint SDEdit pass over 1024-px tiles, at strength 0.50 and then 0.45. Colour lock on. **No ControlNet.** |
| **C** | The same passes **with our ControlNet** on the window's own Canny edges, scale 0.8 for the first 80% of the steps. This is the recipe used for the final window. |

The prompts, seeds, strengths, tiles and colour lock are identical. B and C differ only in the ControlNet.

The original 704 × 1408 painting of the final window was not kept, so this window was regenerated. It is a different design from the committed window.

## Results

The ×4 results (2816 × 5632) are measured against the guide, which is the Canny edges of the SDXL painting. Lines are compared at 1408 × 2816 with a 3 px tolerance.

| | Lead lines kept | New or moved lines | Fine detail (vs A) | Drift from the painting |
|---|---:|---:|---:|---:|
| A: SDXL only, upscaled | 88% | 12% | ×1.0 | 0 |
| B: detail passes, no ControlNet | 78% | 30% | ×4.4 | 11.6 |
| C: detail passes + our ControlNet | **85%** | **24%** | ×3.9 | **10.6** |

- **Lead lines kept:** the share of the guide's lines that are still lines in the result.
- **New or moved lines:** the share of the result's lines that are not in the guide.
- **Fine detail:** mean |Laplacian| relative to A.
- **Drift:** mean colour change from A after a 16-px blur, in 0–255 units.

![ablation](fig_controlnet_ablation.jpg)

## What it shows

- **SDXL alone is too soft for glass (A).** At the size the window is seen in a 1920-px render, faces are smeared and the lead is blurred. That is why the window needs the detail passes at all.
- **Detail without the ControlNet changes the window (B).** The passes add about 4× the fine detail, but they also repaint the content:
  - the figure gets new hair, a new pose and new hands
  - new figures holding a chalice appear above her
  - a tenth of the original lead lines are lost
  - 30% of the result's lines are new
  In glass the lead is the structure. A repainted or invented line changes which piece of glass the light crosses, so the glass no longer matches the design the team chose.
- **With the ControlNet, the window keeps its design (C).** The figure keeps the original veil, pose and crossed hands while gaining sharp detail. Lost lead falls from 22% to 15%, invented lines from 30% to 24%, and drift is lower.
- **What it costs:** slightly less added detail (×3.9 against ×4.4).

The effect is real but moderate in the numbers. It is clearest in the content: B repaints the figure and C keeps it.

## Limits

- **One window, one seed.** It is not a statistical study.
- **The light is not measurably different.** The 12:30 floor pools of A, B and C were rendered too (`outputs/v2/renders/ablation_*`). At the camera's distance they look alike, so we make no claim about the projected light. The difference is in the window the viewer sees and in its lead structure.
