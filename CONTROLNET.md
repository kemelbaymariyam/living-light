# The team line/sketch ControlNet

Living Light uses one learned module besides SDXL Base 1.0: a line/sketch ControlNet that our team trained. This file covers what it is, how it was trained and evaluated, and what it does in this project.

- **In this repository:** [`controlnet/`](controlnet/) is an exact copy of commit `f198951` of <https://github.com/selim-hk/sdxl-line-sketch-controlnet>. That commit is the release used for the window (checkpoint step 3,459, weights SHA-256 `fb0e372383a88e3cb9007fbe18bf59425b683f3fa0a49dcbf53b4e3b27192436`), with its training code (`controlnet/code/`) and data manifests with per-image attribution (`controlnet/data/`).
- **Nothing to download:** the weights (36 fp16 shards, 2.4 GB) are included; `tools/window/sdxl_window.py` finds `controlnet/` automatically. The upstream repository is private, so this copy is the reference.
- **Use the pin, not `main`.** The ControlNet repository's `main` branch has since moved to a later checkpoint ("run-dense2" step 750, 328,008 images seen). That checkpoint was not used here, so the pin is what reproduces the window.

## What it is

- **Architecture:** a full SDXL ControlNet (Zhang et al., ICCV 2023) with 1,251,014,160 parameters, using diffusers `ControlNetModel`. It was initialised as a copy of the SDXL UNet's encoder (`ControlNetModel.from_unet`) and trained while SDXL Base 1.0 stayed frozen.
- **What it does:** it makes SDXL follow the main lines of a line drawing or an edge map (rooflines, outlines, window rows, horizon, lead lines) in any style.
- **What was not used:** no downloaded ControlNet, adapter or LoRA was used, fine-tuned from, distilled from or compared against.

## Training data

- **Images:** 38,074 photographs from the Open Images V7 train split, each licensed CC BY 2.0. Every manifest row has per-image attribution: creator, Flickr page, original URL and licence.
- **Captions:** human-written Localized Narratives (Pont-Tuset et al., ECCV 2020; CC BY 4.0), used as prompts.
- **Excluded:**
  - model-generated images or captions, and web scrapes such as LAION
  - captions that mention drawings, paintings, renderings or posters
  - near-duplicates of held-out images (pHash ≤ 8 and dHash ≤ 11)
  - held-out creators and named landmarks
- **Mix:** 60% architecture and urban scenes, 25% landscape, 15% other.

## Training conditions

Conditions are computed on the fly with classical image processing (OpenCV and NumPy):

| Share | Condition |
|---|---|
| 40% | Canny, thresholds 100/200, 64/128, 128/248 or 160/240, with an optional blur |
| 30% | binarised XDoG (Winnemöller et al., 2012) |
| 30% | sketch-like maps: small components removed, 0–40% of lines dropped, 1–3 px thickening, ≤ 1.4% affine jitter |

The sketch-like maps teach it to follow sparse, imperfect lines, not only exact photo edges.

## Training recipe

| | |
|---|---|
| Stage 1 | 100,000 images at 512×512 (38,074 unique photos), 32 images per update |
| Stage 2 | 4,008 images at 1024×768 or 768×1024 (3,600 photos, never upscaled), 12 images per update |
| Objective | ε-prediction MSE. Timesteps are 50% uniform and 50% cubic high-noise-biased (as in T2I-Adapter). 50% of prompts are empty, so classifier-free guidance keeps working. |
| Optimiser | AdamW 8-bit (Dettmers et al., ICLR 2022), lr 1e-5, 500-update warm-up, weight decay 0.01, gradient clip 1.0, fp32 master weights |
| Frozen parts | SDXL UNet in bf16. VAE latents and text embeddings are cached. |
| Hardware | one 20 GB A100 vGPU, about 13 images/s at 512 px |
| Kept | step 3,459 (104,008 images seen): the best locked control score among the checkpoints, plus visual review |

## Evaluation

The probe set is locked by SHA-256. It holds:
- 8 held-out photos, each as Canny and as XDoG
- 6 code-drawn line drawings
- one team photo

**Control score** is the mean, over the probes, of edge F1(output, its own guide) − edge F1(output, an unrelated guide). Canny of the output is compared with the thinned guide at 3 px tolerance per 1024 px, so a model that ignores the guide scores 0.

| Checkpoint | Seed sets | Control score | Drawings | Held-out photos | Team photo |
|---|---:|---:|---:|---:|---:|
| plain SDXL | 4 | −0.002 ± 0.008 | +0.002 | −0.008 | +0.063 |
| **team ControlNet (used)** | 6 | **+0.333 ± 0.009** | +0.219 | +0.372 | +0.389 |

All 6 drawings and about 14 of the 16 held-out photo guides visibly follow their main lines. Its known weakness is that very sparse, dark guides are followed only weakly.

## What it does in Living Light

**It adds detail at high resolution without changing the window.**

1. **The base painting is too soft.** SDXL paints the window at about one megapixel (704 × 1408). Seen in a 1920-px render, that is too soft: faces blur, lead lines are fuzzy, and the glass projects mushy colour onto the floor.
2. **Detail comes from repainting.** To reach 2816 × 5632 we upscale and let SDXL repaint the image in overlapping 1024-px tiles at partial strength (0.50, then 0.45). That adds real detail: faces, drapery folds, glass texture.
3. **Repainting alone moves the window.** Each tile changes what it sees a little, so lead lines shift or break, shapes wander, and tiles invent new lead. In the glass, the lead *is* the window's structure, so a moved or invented line changes which piece of glass the light passes through.
4. **The ControlNet pins the lines.** It is conditioned on the window's **own** Canny edges, so it holds every lead line and the composition where SDXL first put them, while SDXL adds detail inside the panes. That is why its input is the window's own edges and not any outside image: it only preserves what SDXL already made.

The ablation below measures this.

## The ablation

`tools/window/controlnet_ablation.py` makes the same window three ways. Only the ControlNet differs between B and C:

| | Window | Detail passes |
|---|---|---|
| A | SDXL painting, upscaled ×4 with Lanczos | none |
| B | same | ×2 at strength 0.50, then ×4 at 0.45, colour lock on, **no ControlNet** |
| C | same | same passes **with our ControlNet** on the window's own edges (scale 0.8): the recipe used |

Result on one regenerated window (details in [`reports/kaist/controlnet_ablation.md`](reports/kaist/controlnet_ablation.md)):

| | Lead lines kept | New or moved lines | Fine detail | Drift |
|---|---:|---:|---:|---:|
| A: SDXL only | 88% | 12% | ×1.0 | 0 |
| B: no ControlNet | 78% | 30% | ×4.4 | 11.6 |
| C: our ControlNet | **85%** | **24%** | ×3.9 | **10.6** |

- Without the ControlNet, the detail passes repaint the content: new hair, pose and hands, and new figures appear.
- With it, the window keeps its design while gaining nearly the same detail.
- The effect is moderate in the numbers and clear in the images.
- At the camera's distance the floor light pools look alike, so we make no claim about the projected light.

## Licence and citation

- **Weights:** derived from SDXL Base 1.0, so the CreativeML Open RAIL++-M terms apply.
- **Training images:** CC BY 2.0 (Open Images). **Captions:** CC BY 4.0 (Localized Narratives).
- **Cite:** ControlNet (Zhang, Rao, Agrawala, ICCV 2023); SDXL (Podell et al., 2023); Open Images (Kuznetsova et al., IJCV 2020); Localized Narratives (Pont-Tuset et al., ECCV 2020); XDoG (Winnemöller et al., C&G 2012); T2I-Adapter (Mou et al., AAAI 2024); 8-bit optimisers (Dettmers et al., ICLR 2022); Canny (TPAMI 1986).
