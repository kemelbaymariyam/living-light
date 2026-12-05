# Window and chapel-painting scripts

These scripts make the stained-glass window and the chapel's SDXL paintings. They use only SDXL Base 1.0 and the team line/sketch ControlNet (see [`../../CONTROLNET.md`](../../CONTROLNET.md)).

| Script | What it does | Needs |
|---|---|---|
| `sdxl_window.py` | **Self-contained**, diffusers only. Commands: `gen-text` (the window from text), `own-guide` (Canny edges of that window), `hires` (the ×2 and ×4 detail passes with the team ControlNet; `--cn-scale 0` turns it off), `texture` (the chapel paintings). | SDXL Base 1.0 (Hugging Face) and `LIVINGLIGHT_CN_DIR` |
| `controlnet_ablation.py` | The same window without and with the ControlNet: measures and light-pool renders | as above |
| `kaist_light_asset.py --lead paint --crop ...` | Turns a ×4 painting into the Living Light glass asset (`outputs/v2/glass/<design>/`) | NumPy, SciPy, Pillow |
| `kaist_glass.py` | The original scripts that made the committed window and paintings | the team's `infiniteworld` samplers (`campus_grand_zoom`, `grand_zoom_cn`, `campus_panorama_cn`), which are not in this repository |

`sdxl_window.py` re-implements `kaist_glass.py` with the same prompts, sizes, strengths, tiles, ControlNet schedule and colour lock, so the window and paintings can be regenerated from this repository alone.

Its sampler internals (DDIM, trailing spacing) differ from `infiniteworld`'s, so a seed gives a new painting of the same design, not the identical image. The exact assets used for the results are committed:
- the window: `viewer2/glass_church_s3.png` and `viewer2/surf_church_s3.png`
- the paintings: `assets/chapel/`

```bash
export HF_HOME=~/.cache/huggingface                      # where stabilityai/stable-diffusion-xl-base-1.0 is cached
git clone https://github.com/selim-hk/sdxl-line-sketch-controlnet ~/sdxl-line-sketch-controlnet
export LIVINGLIGHT_CN_DIR=~/sdxl-line-sketch-controlnet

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
