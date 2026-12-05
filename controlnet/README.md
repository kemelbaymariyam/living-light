# SDXL line/sketch ControlNet (team-trained)

A full SDXL ControlNet (1,251,014,160 parameters, diffusers `ControlNetModel`) trained by our team on top of the frozen
**stabilityai/stable-diffusion-xl-base-1.0**. It makes SDXL follow the main lines of a simple line drawing or a Canny map:
rooflines, building outlines, window rows, horizon, tree and water edges. It works across styles (watercolor, anime,
ink, oil, photo) at conditioning scale ≤ 1.0.

No downloaded ControlNet, LoRA or adapter weights were used, fine-tuned from, distilled from or compared against. The
ControlNet was cloned from the SDXL UNet (`ControlNetModel.from_unet`) and trained only on CC BY 2.0 photographs with
human-written captions. All conditions were produced by classical image processing.

## Usage

```python
import cv2, numpy as np, torch
from PIL import Image
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline, DPMSolverMultistepScheduler

# git clone https://github.com/selim-hk/sdxl-line-sketch-controlnet  (weights: 36 safetensors shards < 90 MB + index)
controlnet = ControlNetModel.from_pretrained("sdxl-line-sketch-controlnet", variant="fp16", torch_dtype=torch.float16)
pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", controlnet=controlnet, variant="fp16", torch_dtype=torch.float16,
).to("cuda")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2, use_karras_sigmas=True)

# Guide: white lines on black, 3 channels. From a photo: Canny(100, 200). From a dark-on-white drawing:
# grayscale -> invert -> threshold (see code/kaist_style_generator.py --sketch).
gray = np.asarray(Image.open("guide_or_photo.png").convert("L").resize((768, 1024)))
guide = Image.fromarray(cv2.Canny(gray, 100, 200)).convert("RGB")

image = pipe("a watercolor painting of a modern campus building", image=guide, width=768, height=1024,
             num_inference_steps=20, guidance_scale=5.4, controlnet_conditioning_scale=1.0,
             control_guidance_end=0.91, generator=torch.Generator("cuda").manual_seed(190)).images[0]
```

The fp16 weights are stored as 36 diffusers safetensors shards (`diffusion_pytorch_model.fp16-000NN-of-00036.safetensors` +
`diffusion_pytorch_model.safetensors.index.fp16.json`) to stay under GitHub's 100 MB file limit; `from_pretrained` loads them
directly and they are bit-identical to the single-file export (SHA-256 of the single file in `training.json`).

Recommended settings: 20 DPM++ 2M Karras steps, CFG 5.4, control end 0.91. Use conditioning scale 1.0 for sparse drawings.
For dense photo Canny maps, 0.7 lets the style change more while keeping the layout (`examples/kaist-styles-strength-*.png`).
One 768×1024 generation (fp16, fp32 VAE decode) peaks at 12.0 GiB of allocated GPU memory.

`code/kaist_style_generator.py` is the command-line generator. Use `--edge-input` for white-on-black line maps and
`--sketch` for dark-on-white drawings.

## Results

The probe set is locked by SHA-256 in `probes/lock.json`: 8 held-out photos × {Canny, XDoG}, 6 code-drawn line drawings
and one Canny map of a team photo (768×1024). Settings are as above with conditioning scale 1.0. Styles rotate
through watercolor, anime and photo.

**Control score** = mean over probes of [edge F1(output, its guide) − edge F1(output, a fixed different guide)].
Edge F1 compares Canny(100,200) of the output with the thinned guide at 3 px tolerance per 1024 px. Plain SDXL scores ≈ 0.
Values below are mean ± standard error over seed sets.

| checkpoint | seed sets | control score | drawings | held-out photos | team photo |
|---|---:|---:|---:|---:|---:|
| plain SDXL | 4 | −0.002 ± 0.008 | +0.002 | −0.008 | +0.063 |
| starting checkpoint (team, earlier run) | 4 | +0.335 ± 0.012 | +0.465 | +0.287 | +0.313 |
| **this model** | 6 | **+0.333 ± 0.009** | +0.219 | **+0.372** | **+0.389** |

- Visually, at scale 1.0, all 6 drawings and about 14 of 16 held-out photo guides follow the main lines
  (`examples/probes-deliverable-step-003459.png`; starting point: `examples/probes-start-checkpoint-A.png`).
- Against the starting checkpoint, this model scores higher on photos and lower on drawings. The starting checkpoint
  follows drawings by painting flat, posterized fills. This model reproduces the drawn lines about as often (recall 0.84
  vs 0.88) but renders natural texture, and the extra edges lower F1.
- Known weaknesses:
  - very sparse, dark guides are followed weakly;
  - a green glow sometimes appears on distant buildings;
  - content-changing prompts (snow, neon night) restyle weakly at scale 1.0 on dense photo Canny maps.

## Training

| | |
|---|---|
| Base | SDXL Base 1.0, frozen (UNet bf16, VAE fp32 for cached latents, both text encoders for cached embeddings) |
| Images seen | **104,008**: 100,000 at 512×512 (38,074 unique photos) + 4,008 at 1024×768 / 768×1024 (3,600 photos, never upscaled) |
| Objective | ε-MSE; timesteps 50% uniform + 50% cubic high-noise-biased (T2I-Adapter); 50% empty prompts |
| Optimizer | AdamW8bit, lr 1e-5, 500-update warmup, weight decay 0.01, grad-norm clip 1.0; fp32 master weights |
| Batch | 32 images/update at 512 px (16 × 2), 12 at 1024 px (6 × 2) |
| Conditions | 40% Canny (thresholds 100/200, 64/128, 128/248, 160/240, optional blur); 30% binarized XDoG; 30% sketch-like (small components removed, 0–40% of lines dropped, 1–3 px thickening, ≤1.4% affine jitter) |
| Hardware | one 20 GB A100 vGPU, ≈13 images/s at 512 px (≈93% GPU utilization) |

`code/` holds the full pipeline: data selection and download, dedupe, latent caching, trainer, probes and the
generator. The scripts expect the original project layout (`/root/creative_gen`); `code/scripts/controlnet_strong/env.sh`
sets the paths. `training.json` records the probe history and the export's SHA-256.

## Data and licenses

- Images: **Open Images V7** train split, photos with per-image **CC BY 2.0**. Downloaded from the official bucket and
  deduplicated (pHash/dHash) against all held-out sets.
- Captions: **Localized Narratives** (human-written, **CC BY 4.0**).
- No model-generated images or captions; no web scrapes such as LAION.
- Per-image attribution (creator, profile, Flickr page, original URL, license, caption license) is in every manifest
  row: `data/train-512.jsonl.gz`, `data/train-1024.jsonl.gz`, `data/train-1024-all.jsonl.gz`.
- Dataset links, counts and citations: `data/SOURCES.md`.
- The weights derive from SDXL Base 1.0 and are distributed under its **CreativeML Open RAIL++-M** license terms.

Citations: ControlNet (Zhang, Rao, Agrawala, ICCV 2023); SDXL (Podell et al., 2023); T2I-Adapter (Mou et al., 2023);
Open Images V4 (Kuznetsova et al., IJCV 2020); Localized Narratives (Pont-Tuset et al., ECCV 2020); Canny (TPAMI 1986);
XDoG (Winnemöller et al., C&G 2012); 8-bit optimizers (Dettmers et al., ICLR 2022).

## License

Weights: derived from SDXL Base 1.0, CreativeML Open RAIL++-M terms apply. Code: written by the team for this project.
Training images: CC BY 2.0 (Open Images, per-image attribution in `data/`); captions: CC BY 4.0 (Localized Narratives).
