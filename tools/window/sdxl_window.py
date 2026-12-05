"""Self-contained SDXL generation for the KAIST window and the chapel paintings (no `infiniteworld` needed).

The original scripts in this folder (`kaist_glass.py`) import SDXL samplers from the team's `infiniteworld`
repository. This file re-implements the same steps with diffusers only, using the two allowed models:

    stabilityai/stable-diffusion-xl-base-1.0      (Hugging Face; set HF_HOME to reuse a local cache)
    the team line/sketch ControlNet               (submodule controlnet/, or LIVINGLIGHT_CN_DIR)

Commands (outputs go to outputs/kaist-glass/repro/):

    gen-text   SDXL from noise with the window prompt, 704 x 1408, 30 steps, CFG 6.5, ControlNet off
    own-guide  Canny (100/200) of a generated window at 704 x 1408, specks under 30 px removed
    hires      Lanczos x2 + unsharp mask, then ONE joint SDEdit pass over overlapping 1024-px tiles
               (MultiDiffusion): the team ControlNet on the window's own edges holds the lead lines
               (scale 0.8 for the first 80 % of the steps; --cn-scale 0 switches it off for the ablation),
               and an ILVR-style low-pass lock keeps each pane's colour until 70 % of the steps
    texture    the chapel paintings: SDXL from noise in one joint pass; the fresco wraps round without a seam

    python tools/window/sdxl_window.py gen-text --seed 3
    python tools/window/sdxl_window.py own-guide outputs/kaist-glass/repro/church-s3.png
    python tools/window/sdxl_window.py hires outputs/kaist-glass/repro/church-s3.png --strength 0.50 \
           --guide outputs/kaist-glass/repro/church-s3-guide.png
    python tools/window/sdxl_window.py hires outputs/kaist-glass/repro/church-s3-x2.png --strength 0.45 \
           --guide outputs/kaist-glass/repro/church-s3-guide.png --out outputs/kaist-glass/repro/church-s3-x4.png
    python tools/window/sdxl_window.py texture --names chapel_fresco --seed 7

Sampler: DDIM (30 steps, trailing spacing, eta 0) with classifier-free guidance; tiles of 128 latents at stride 96,
their noise predictions averaged where they overlap. The prompts, sizes, strengths, ControlNet schedule and lock are
those of kaist_glass.py. The sampler's internals differ from infiniteworld's, so a given seed gives a different
(not the identical) painting; the committed window asset in viewer2/ is the one used for the results.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "kaist-glass" / "repro"
SIZE = (704, 1408)
SDXL = os.environ.get("LIVINGLIGHT_SDXL", "stabilityai/stable-diffusion-xl-base-1.0")

# ---- prompts: copied from kaist_glass.py ------------------------------------------------------------------------
TEXT_TAIL = ("front view of one single tall stained glass window with a round arched top, the window fills the whole "
             "image, heavy black lead came between every piece of glass, backlit by bright daylight, luminous jewel-"
             "toned glass, flat and symmetrical, intricate, masterpiece, sharp detail")
TEXT_THEMES = {"church": "a gothic church window: saints and angels in flowing robes under arches, a dove and rays of "
                         "light, deep ruby red, cobalt blue, emerald green and gold glass"}
TEXT_NEG = ("wall, stone, brick, room, interior, floor, curtains, perspective, tilted, cropped, two windows, multiple "
            "windows, photo frame, blurry, out of focus, low contrast, watermark, signature, text, letters, words")
PAINT = {"church": ("every face, hand and robe hand-painted in fine grisaille detail, soft folds of drapery, a glowing "
                    "golden halo, rippled antique glass texture with seeds and streaks")}

TEX_SIZE = {"chapel_floor": (1152, 2048), "chapel_vault": (2048, 1536), "chapel_fresco": (12288, 1024),
            "chapel_stone": (1024, 1024), "altar_frontal": (1024, 640), "altar_linen": (1024, 512),
            "bronze": (1024, 1024)}
CIRCULAR = {"chapel_fresco"}
_FRESCO = ("a faded medieval fresco covering a chapel wall, flat frontal view, warm ochre plaster painted with "
           "thin red double lines imitating stone blocks, a small red and blue flower in each block, a painted red "
           "curtain with soft folds along the bottom, a narrow blue and gold ornamental frieze along the top, aged "
           "cracked plaster, even soft light")
TEX = {
    "altar_frontal": ("an embroidered altar frontal cloth filling the entire frame edge to edge, deep crimson velvet, "
                      "one large gold embroidered cross exactly in the centre, a symmetrical gold border all around, "
                      "a gold fringe along the bottom edge, flat front view, even soft light, highly detailed textile"),
    "altar_linen": ("a plain white linen altar cloth with a fine lace edge, seen flat from directly above, even soft "
                    "light, highly detailed fabric texture, no objects, no text"),
    "bronze": ("an aged bronze metal surface with dark brown patina and worn golden highlights, seen flat, even soft "
               "light, highly detailed seamless metal texture, no objects, no text"),
    "chapel_fresco": _FRESCO,
    "chapel_stone": ("a flat surface of smooth dressed pale limestone, fine sandy grain, subtle warm ivory and grey "
                     "tones, soft weathering, seen straight on, even soft light, highly detailed seamless texture"),
    "chapel_floor": ("the stone floor of an old chapel seen from directly above: large worn limestone flagstones in "
                     "warm grey and pale ochre, smooth polished paths, fine cracks, orthographic, even soft light, "
                     "highly detailed texture, no furniture, no people"),
    "chapel_vault": ("a medieval fresco painted on a chapel ceiling, seen flat: a deep ultramarine blue sky "
                     "scattered with small gilded eight-pointed stars, thin red and gold ornamental borders, aged "
                     "plaster with soft cracks, even soft light, highly detailed texture, no figures, no text"),
}
TEX_NEG = {"chapel_fresco": "window, door, arch, column, people, figure, face, text, letters, watermark, blurry, "
                            "perspective, vanishing point, photo frame",
           "altar_frontal": "two crosses, several crosses, background, table, floor, wall, tilted, folded, shadow, "
                            "people, figure, face, text, letters, watermark, blurry, perspective",
           "altar_linen": "objects, candles, people, text, watermark, blurry, perspective, table edge",
           "bronze": "objects, people, text, watermark, blurry, perspective, rust holes",
           "chapel_stone": "joints, mortar, bricks, blocks, cracks, holes, window, text, watermark, blurry, perspective"}
TEX_NEG_DEFAULT = "window, door, people, text, watermark, blurry, perspective, vanishing point"


def cn_dir():
    for env in ("LIVINGLIGHT_CN_DIR", "INFINITEWORLD_CN_DIR"):
        if os.environ.get(env):
            return Path(os.environ[env])
    for p in (ROOT / "controlnet", Path.home() / ".cache/infiniteworld/sdxl-line-sketch-controlnet"):
        if (p / "config.json").exists():               # the submodule (git submodule update --init controlnet)
            return p
    sys.exit("Run `git submodule update --init controlnet` (the team ControlNet, pinned to the release used), "
             "or set LIVINGLIGHT_CN_DIR to a clone of https://github.com/selim-hk/sdxl-line-sketch-controlnet at f198951")


def starts(n, w, stride):
    """Window origins along one axis: every `stride`, the last one flush with the end."""
    if n <= w:
        return [0]
    s = list(range(0, n - w, stride))
    return s + [n - w] if s[-1] != n - w else s


def edges(img, lo=100, hi=200, min_len=0):
    import cv2
    e = cv2.Canny(np.asarray(img.convert("L")), lo, hi) > 0
    if min_len:
        lab, n = ndimage.label(e, structure=np.ones((3, 3)))
        sizes = ndimage.sum(e, lab, range(1, n + 1))
        e = np.isin(lab, 1 + np.where(sizes >= min_len)[0])
    return e


class Sampler:
    def __init__(self, device="cuda"):
        from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionXLControlNetPipeline
        self.dev = device
        cn = ControlNetModel.from_pretrained(cn_dir(), variant="fp16", torch_dtype=torch.float16)
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(SDXL, controlnet=cn, variant="fp16",
                                                                   torch_dtype=torch.float16)
        pipe.to(device)
        pipe.vae.to(torch.float32)                 # SDXL's fp16 VAE overflows; encode and decode in fp32
        pipe.vae.enable_tiling()
        self.pipe, self.unet, self.cn, self.vae = pipe, pipe.unet, cn, pipe.vae
        self.sched = DDIMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing",
                                               clip_sample=False, set_alpha_to_one=False)
        self.sf = self.vae.config.scaling_factor
        self._emb = {}

    # -------------------------------------------------------------------------------------------------- vae
    @torch.no_grad()
    def encode(self, img):
        x = torch.from_numpy(np.asarray(img.convert("RGB"), np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        return self.vae.encode(x.to(self.dev)).latent_dist.mean * self.sf

    @torch.no_grad()
    def decode(self, lat, circular=False):
        pad = 16 if circular else 0
        if pad:                                    # decode with wrapped columns so the seam matches
            lat = torch.cat([lat[..., -pad:], lat, lat[..., :pad]], -1)
        x = self.vae.decode(lat.float() / self.sf).sample[0]
        if pad:
            x = x[..., pad * 8:-pad * 8]
        x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(x)

    # ------------------------------------------------------------------------------------------------ text
    @torch.no_grad()
    def embed(self, prompt, negative):
        k = (prompt, negative)
        if k not in self._emb:
            pe, npe, pp, npp = self.pipe.encode_prompt(prompt, device=self.dev, num_images_per_prompt=1,
                                                       do_classifier_free_guidance=True, negative_prompt=negative)
            self._emb[k] = (torch.cat([npe, pe]), torch.cat([npp, pp]))
        return self._emb[k]

    # ----------------------------------------------------------------------------------------------- sample
    @torch.no_grad()
    def eps(self, x, t, prompt, negative, cfg, hw, ctl=None, cn_scale=0.0):
        pe, pooled = self.embed(prompt, negative)
        h, w = hw
        tids = torch.tensor([[h, w, 0, 0, h, w]] * 2, device=self.dev, dtype=torch.float16)
        added = {"text_embeds": pooled, "time_ids": tids}
        xin = torch.cat([x, x]).half()
        down = mid = None
        if ctl is not None and cn_scale > 0:
            down, mid = self.cn(xin, t, encoder_hidden_states=pe, controlnet_cond=torch.cat([ctl, ctl]),
                                conditioning_scale=cn_scale, added_cond_kwargs=added, return_dict=False)
        out = self.unet(xin, t, encoder_hidden_states=pe, added_cond_kwargs=added,
                        down_block_additional_residuals=down, mid_block_additional_residual=mid,
                        return_dict=False)[0].float()
        u, c = out.chunk(2)
        return u + cfg * (c - u)

    @staticmethod
    def lowpass(x, sigma):
        r = int(3 * sigma)
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
        k = (k / k.sum())
        c = x.shape[1]
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)

    @torch.no_grad()
    def joint(self, known, prompt, negative, origins, win, seed, steps=30, cfg=6.0, strength=1.0, control=None,
              cn_scale=0.0, cn_end=0.8, gain=0.0, lock_until=0.0, sigma=2.0, circular=False):
        """MultiDiffusion SDEdit: denoise `known` (latents) from `strength` with overlapping windows."""
        sch = self.sched
        sch.set_timesteps(steps, device=self.dev)
        k0 = steps - int(round(steps * strength))
        ts = sch.timesteps[k0:]
        g = torch.Generator(self.dev).manual_seed(seed)
        noise = torch.randn(known.shape, generator=g, device=self.dev, dtype=torch.float32)
        x = noise.clone() if strength >= 1 else sch.add_noise(known.float(), noise, ts[:1])
        ctl = None
        if control is not None:
            ctl = torch.from_numpy(np.asarray(control.convert("RGB"), np.float32) / 255).permute(2, 0, 1)[None]
            ctl = ctl.to(self.dev, torch.float16)
        H, W = known.shape[-2:]
        th, tw = win
        for i, t in enumerate(ts):
            frac = (k0 + i) / steps
            acc = torch.zeros_like(x)
            cnt = torch.zeros(1, 1, H, W, device=self.dev)
            for (y0, x0) in origins:
                xi = (torch.arange(x0, x0 + tw, device=self.dev) % W) if circular else None
                xw = x[..., y0:y0 + th, :].index_select(3, xi) if circular else x[..., y0:y0 + th, x0:x0 + tw]
                c = None
                if ctl is not None and cn_scale > 0 and frac < cn_end:
                    c = ctl[..., y0 * 8:(y0 + th) * 8, x0 * 8:(x0 + tw) * 8]
                e = self.eps(xw, t, prompt, negative, cfg, (th * 8, tw * 8), c, cn_scale)
                if circular:
                    acc[..., y0:y0 + th, :].index_add_(3, xi, e)
                    cnt[..., y0:y0 + th, :].index_add_(3, xi, torch.ones_like(e[:, :1]))
                else:
                    acc[..., y0:y0 + th, x0:x0 + tw] += e
                    cnt[..., y0:y0 + th, x0:x0 + tw] += 1
            x = sch.step(acc / cnt, t, x).prev_sample
            if gain > 0 and frac < lock_until and i + 1 < len(ts):      # ILVR-style low-pass colour lock
                ref = sch.add_noise(known.float(), noise, ts[i + 1:i + 2])
                x = x + gain * (self.lowpass(ref, sigma) - self.lowpass(x, sigma))
        return x


# ------------------------------------------------------------------------------------------------------- commands
def meta(path, **kw):
    Path(path).with_suffix(".json").write_text(json.dumps(kw, indent=1))


def cmd_gen_text(a):
    smp = Sampler()
    OUT.mkdir(parents=True, exist_ok=True)
    W, H = SIZE
    for seed in a.seeds:
        prompt = f"{TEXT_THEMES['church']}, {TEXT_TAIL}"
        t0 = time.time()
        lat = smp.joint(torch.zeros(1, 4, H // 8, W // 8, device="cuda"), prompt, TEXT_NEG, [(0, 0)], (H // 8, W // 8),
                        seed, steps=a.steps, cfg=a.cfg, strength=1.0)
        f = OUT / f"church-s{seed}.png"
        smp.decode(lat).save(f)
        meta(f, prompt=prompt, negative=TEXT_NEG, seed=seed, steps=a.steps, cfg=a.cfg, controlnet=None, size=SIZE)
        print(f, f"{time.time() - t0:.0f}s", flush=True)


def own_guide(src, min_len=30):
    img = Image.open(src).convert("RGB").resize(SIZE, Image.LANCZOS)
    e = edges(img, 100, 200, min_len)
    f = Path(src).with_name(Path(src).stem + "-guide.png")
    Image.fromarray((e * 255).astype(np.uint8)).convert("RGB").save(f)
    return f


def cmd_own_guide(a):
    for s in a.images:
        print(own_guide(s, a.min_len))


def cmd_hires(a, smp=None):
    smp = smp or Sampler()
    src = Image.open(a.image).convert("RGB")
    big0 = src.resize((src.width * 2, src.height * 2), Image.LANCZOS)
    big = big0.filter(ImageFilter.UnsharpMask(radius=4, percent=70, threshold=2))
    W, H = big.size
    g = np.asarray(Image.open(a.guide).convert("L").resize((W, H), Image.NEAREST)) > 127
    ctl = Image.fromarray((g * 255).astype(np.uint8))
    th = tw = 128
    origins = [(y, x) for y in starts(H // 8, th, 96) for x in starts(W // 8, tw, 96)]
    p = f"{TEXT_THEMES['church']}, {PAINT['church']}, {TEXT_TAIL}"
    t0 = time.time()
    lat = smp.joint(smp.encode(big), p, TEXT_NEG, origins, (th, tw), a.seed, steps=30, cfg=6.0,
                    strength=a.strength, control=ctl, cn_scale=a.cn_scale, cn_end=0.8, gain=a.gain,
                    lock_until=0.7, sigma=2.0)
    out = Path(a.out) if a.out else Path(a.image).with_name(Path(a.image).stem.split("-x")[0] + f"-x{W // SIZE[0]}.png")
    smp.decode(lat).save(out)
    meta(out, source=str(a.image), size=[W, H], prompt=p, negative=TEXT_NEG, strength=a.strength,
         cn_scale=a.cn_scale, cn_end=0.8, lock_gain=a.gain, lock_until=0.7, seed=a.seed, windows=len(origins),
         guide=str(a.guide), controlnet=str(cn_dir()), seconds=round(time.time() - t0, 1))
    print(out, f"{time.time() - t0:.0f}s", flush=True)
    return out


def cmd_texture(a):
    smp = Sampler()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        W, H = TEX_SIZE[name]
        th, tw = min(128, H // 8), min(128, W // 8)
        ys = starts(H // 8, th, 96)
        circ = name in CIRCULAR
        n = int(np.ceil((W // 8) / 96))
        xs = [round(k * (W // 8) / n) for k in range(n)] if circ else starts(W // 8, tw, 96)
        lat = smp.joint(torch.zeros(1, 4, H // 8, W // 8, device="cuda"), TEX[name], TEX_NEG.get(name, TEX_NEG_DEFAULT),
                        [(y, x) for y in ys for x in xs], (th, tw), a.seed, steps=30, cfg=6.0, strength=1.0,
                        circular=circ)
        f = OUT / f"tex-{name}.jpg"
        smp.decode(lat, circular=circ).save(f, quality=92)
        print(f, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-text")
    g.add_argument("--seeds", type=int, nargs="+", default=[3])
    g.add_argument("--steps", type=int, default=30)
    g.add_argument("--cfg", type=float, default=6.5)
    o = sub.add_parser("own-guide")
    o.add_argument("images", nargs="+")
    o.add_argument("--min-len", type=int, default=30)
    h = sub.add_parser("hires")
    h.add_argument("image")
    h.add_argument("--guide", required=True)
    h.add_argument("--strength", type=float, default=0.5)
    h.add_argument("--cn-scale", type=float, default=0.8, help="0 = no ControlNet (ablation)")
    h.add_argument("--gain", type=float, default=0.5)
    h.add_argument("--seed", type=int, default=5)
    h.add_argument("--out", default=None)
    t = sub.add_parser("texture")
    t.add_argument("--names", nargs="+", default=list(TEX_SIZE))
    t.add_argument("--seed", type=int, default=3)
    a = p.parse_args()
    {"gen-text": cmd_gen_text, "own-guide": cmd_own_guide, "hires": cmd_hires, "texture": cmd_texture}[a.cmd](a)


if __name__ == "__main__":
    main()
