# Window and chapel-painting scripts

These scripts make the stained-glass window and the chapel's SDXL paintings. They use only SDXL Base 1.0 and the team line/sketch ControlNet (see [`../../CONTROLNET.md`](../../CONTROLNET.md)).

| Script | What it does | Needs |
|---|---|---|
| `sdxl_window.py` | **Self-contained**, diffusers only. Commands: `gen-text` (the window from text), `own-guide` (Canny edges of that window), `hires` (the ×2 and ×4 detail passes with the team ControlNet; `--cn-scale 0` turns it off), `texture` (the chapel paintings). | SDXL Base 1.0 (Hugging Face) and `controlnet/` |
| `controlnet_ablation.py` | The same window without and with the ControlNet: measures and light-pool renders | as above |
| `kaist_light_asset.py --lead paint --crop ...` | Turns a ×4 painting into the Living Light glass asset (`outputs/v2/glass/<design>/`) | NumPy, SciPy, Pillow |
| `kaist_glass.py` + `glass_sampler.py` | **The scripts that made the committed window and paintings** (`gen-text`, `own-guide`, `hires`, `texture`). Deterministic: seed 3 regenerates the committed window pixel for pixel | SDXL Base 1.0, pinned revision (`python tools/window/glass_sampler.py --download`), and `controlnet/` |

`sdxl_window.py` is an independent re-implementation of the same steps with plain diffusers (same prompts, sizes, strengths, tiles, ControlNet schedule and colour lock). Its sampler internals differ, so a seed gives a new painting of the same design; for the identical images use `kaist_glass.py` (README_KAIST.md, "Reproduce"). The exact assets used for the results are committed:
- the window: `viewer2/glass_church_s3.png` and `viewer2/surf_church_s3.png`
- the paintings: `assets/chapel/`

```bash
export HF_HOME=~/.cache/huggingface                      # where stabilityai/stable-diffusion-xl-base-1.0 is cached
# the team ControlNet is in controlnet/ (release f198951); found automatically

python tools/window/sdxl_window.py gen-text --seeds 1 2 3 4               # pick one; the team picked seed 3
python tools/window/sdxl_window.py own-guide outputs/kaist-glass/repro/church-s3.png
python tools/window/sdxl_window.py hires outputs/kaist-glass/repro/church-s3.png --strength 0.50 \
       --guide outputs/kaist-glass/repro/church-s3-guide.png
python tools/window/sdxl_window.py hires outputs/kaist-glass/repro/church-s3-x2.png --strength 0.45 \
       --guide outputs/kaist-glass/repro/church-s3-guide.png --out outputs/kaist-glass/repro/church-s3-x4.png
python tools/window/kaist_light_asset.py --project . --lead paint --art outputs/kaist-glass/repro/church-s3-x4.png \
       --design church_repro --crop 248,522,2548,5632                       # fit --crop to the painted arch
python tools/window/sdxl_window.py texture --names chapel_fresco --seed 7   # seeds as used for assets/chapel/
python tools/window/sdxl_window.py texture --names chapel_vault chapel_floor chapel_stone altar_linen bronze --seed 3
python tools/window/sdxl_window.py texture --names altar_frontal --seed 2
python tools/window/controlnet_ablation.py                                  # the with/without-ControlNet comparison
```
