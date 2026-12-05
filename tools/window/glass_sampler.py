"""The samplers behind the committed KAIST church window and chapel paintings (tools/window/kaist_glass.py).

Only two models generate images: SDXL Base 1.0 at a pinned Hugging Face revision (SHA-256 checked) and the team
line/sketch ControlNet in controlnet/ (release f198951). No LoRA, adapter or other model is loaded.

    Engine        SDXL Base 1.0 + DDIM, deterministic CUDA settings (same seed -> same image on the same GPU/libraries)
    CNSampler     SDXL with the team ControlNet; run_cn: one image (the window from text uses ControlNet scale 0)
    TiledSampler  one joint MultiDiffusion / SDEdit pass over 1024-px windows (the x2 / x4 window detail passes and
                  the chapel paintings; circular=True wraps the fresco round the room without a seam)

Download SDXL Base 1.0 once (about 7 GB, to ~/.cache/living-light or $LIVINGLIGHT_SDXL):
    python tools/window/glass_sampler.py --download
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before torch: deterministic cuBLAS

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]                    # the repository root
CN_DIR = Path(os.environ.get("LIVINGLIGHT_CN_DIR", str(ROOT / "controlnet")))   # the team ControlNet (release f198951)

# ------------------------------------------------------------------------------ SDXL Base 1.0, pinned

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
CACHE = Path(os.environ.get("LIVINGLIGHT_SDXL", Path.home() / ".cache/living-light/sdxl-base-1.0" / REVISION))
WEIGHTS = {
    "text_encoder": "model.fp16.safetensors",
    "text_encoder_2": "model.fp16.safetensors",
    "unet": "diffusion_pytorch_model.fp16.safetensors",
    "vae": "diffusion_pytorch_model.safetensors",
}
FILES = (["model_index.json", "scheduler/scheduler_config.json"] +
         [f"{part}/{name}" for part, weight in WEIGHTS.items() for name in ("config.json", weight)] +
         [f"{part}/{name}" for part in ("tokenizer", "tokenizer_2")
          for name in ("merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json")])
LOCK = {
 "model_index.json": "6d7b93508390ab91ac5bfbe4aeb4dc2d83f7bb1b05fb069d714b5b0c75f70d44",
 "scheduler/scheduler_config.json": "af3e45a949aff8b8341ab8b811429ec03fee857a700a1d9477363e4fff9666e2",
 "text_encoder/config.json": "39b8b2e4b1949e36969caa425b6c81c68bace99198dd9078ce05d16ad401fe7f",
 "text_encoder/model.fp16.safetensors": "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd",
 "text_encoder_2/config.json": "a892d1c3a69a7e9247a24de2bc1d5891e3109a54696e53be20093af671072c34",
 "text_encoder_2/model.fp16.safetensors": "ec310df2af79c318e24d20511b601a591ca8cd4f1fce1d8dff822a356bcdb1f4",
 "tokenizer/merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
 "tokenizer/special_tokens_map.json": "c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac",
 "tokenizer/tokenizer_config.json": "19d7b034cb0cc3ce9766c2231373ab8aa8991fc72e2c8f76558bfaae3de0d563",
 "tokenizer/vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
 "tokenizer_2/merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
 "tokenizer_2/special_tokens_map.json": "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6",
 "tokenizer_2/tokenizer_config.json": "c9d23941f76a41cbd50eda9290f57be7828f0a7a677939e9ef181f7e12bd1bdf",
 "tokenizer_2/vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
 "unet/config.json": "30ebc70750223e59006f7f2b4e1e6c102570aa19a9c4ae3e1fbe7591332dbae6",
 "unet/diffusion_pytorch_model.fp16.safetensors": "83e012a805b84c7ca28e5646747c90a243c65c8ba4f070e2d7ddc9d74661e139",
 "vae/config.json": "0b331c8ac22ded5f9997a144a575c1d113d6169aff262c353f39015bd24a6264",
 "vae/diffusion_pytorch_model.safetensors": "1598f3d24932bcfe6634e8b618ea1e30ab1d57f5aad13a6d2de446d2199f2341"
}


def checksum(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()                              # (hashlib.file_digest needs Python 3.11)
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def verify(folder=CACHE):
    expected = LOCK
    if sorted(expected) != sorted(FILES):
        raise ValueError("unexpected weight inventory")
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    if actual != set(FILES):
        raise ValueError(f"incomplete or unexpected snapshot {folder}; run python tools/window/glass_sampler.py --download")
    for name in FILES:
        if checksum(folder / name) != expected[name]:
            raise ValueError(f"checksum mismatch for {name}")
    return {"model": MODEL, "revision": REVISION, "files_sha256": expected}


def fetch():
    from concurrent.futures import ThreadPoolExecutor
    CACHE.mkdir(parents=True, exist_ok=True)
    metadata_url = f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true"
    with urllib.request.urlopen(metadata_url, timeout=60) as response:
        data = json.load(response)
    assert data["sha"] == REVISION
    info = {row["rfilename"]: row for row in data["siblings"]}
    expected = LOCK
    needed = sum(info[name]["size"] for name in FILES if not (CACHE / name).exists())
    if shutil.disk_usage(CACHE).free < needed + 2 * 1024**3:
        raise RuntimeError("insufficient download headroom")

    def one(name):
        dest = CACHE / name
        dest.parent.mkdir(exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        if not dest.exists():
            for attempt in range(4):
                try:
                    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true"
                    with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as out:
                        shutil.copyfileobj(src, out, 4 * 1024**2)
                    if tmp.stat().st_size != info[name]["size"]:
                        raise IOError("download truncated")
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            source = tmp
        else:
            source = dest
        sha = checksum(source)
        row = info[name]
        if "lfs" in row:
            valid = sha == row["lfs"]["sha256"]
        else:
            blob = source.read_bytes()
            valid = hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest() == row["blobId"]
        if not valid or (expected and sha != expected[name]):
            raise ValueError(f"upstream digest mismatch for {name}")
        if source == tmp:
            tmp.replace(dest)
        print(name, flush=True)
        return name, sha

    with ThreadPoolExecutor(3) as pool:
        results = dict(pool.map(one, FILES))
    verify()


class Engine:
    def __init__(self, deterministic=True):
        if not torch.cuda.is_available():
            raise RuntimeError("no visible CUDA GPU; use a GPU allocation")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(deterministic)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionXLPipeline
        self.sources = verify()
        vae = AutoencoderKL.from_pretrained(CACHE/"vae", torch_dtype=torch.float32, local_files_only=True, use_safetensors=True)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            CACHE, vae=vae, variant="fp16", torch_dtype=torch.float16,
            use_safetensors=True, local_files_only=True, add_watermarker=False)
        self.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config, clip_sample=False, thresholding=False)
        if self.scheduler.config.timestep_spacing != "leading" or self.pipe.vae_scale_factor != 8:
            raise ValueError("unsupported checkpoint geometry or timestep spacing")
        self.pipe.scheduler = self.scheduler
        self.pipe.vae.enable_tiling()
        self.pipe.vae.tile_sample_min_size = 512
        self.pipe.vae.tile_latent_min_size = 64
        self.cache = {}


    def embeddings(self, text, negative):
        key = (text,negative)
        if key not in self.cache:
            self.pipe.unet.to("cpu")
            for encoder in (self.pipe.text_encoder, self.pipe.text_encoder_2):
                encoder.to("cuda")
            pos, neg, pool, neg_pool = self.pipe.encode_prompt(text, negative_prompt=negative, device="cuda")
            self.cache[key] = (torch.cat([neg,pos]), torch.cat([neg_pool,pool]))
            for encoder in (self.pipe.text_encoder, self.pipe.text_encoder_2):
                encoder.to("cpu")
        return self.cache[key]

    def encode(self, image):
        arr = np.array(image.convert("RGB"), dtype=np.float32) / 127.5 - 1
        pixels = torch.from_numpy(arr).permute(2,0,1)[None].to("cuda")
        vae = self.pipe.vae.to("cuda", dtype=torch.float32)
        return vae.encode(pixels).latent_dist.mode() * vae.config.scaling_factor


# ------------------------------------------------------------------------------ helpers

def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


def gaussian_blur(x, sigma):
    """Separable Gaussian blur of (1,C,H,W) with reflected borders."""
    k = int(sigma * 3) * 2 + 1
    ax = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)


def cyclic_blur(z, sigma):
    """Gaussian low-pass of a latent that wraps around horizontally (no edge where the fresco meets itself)."""
    p = int(4 * sigma) + 1
    zp = torch.cat([z[..., -p:], z, z[..., :p]], dim=-1)
    return gaussian_blur(zp, sigma)[..., p:-p]


def starts(length, window, stride):
    last = length - window
    pos = list(range(0, last + 1, stride))
    if pos[-1] != last:
        pos.append(last)
    return pos


def canny(gray, lo=100, hi=200):
    """OpenCV-style Canny (cv2.Canny(img, lo, hi), aperture 3, L1 gradient) in NumPy/SciPy.
    The ControlNet was trained on cv2.Canny(100, 200) maps; the venv has no OpenCV."""
    g = gray.astype(np.float32)
    gx = ndimage.sobel(g, axis=1, mode="reflect")
    gy = ndimage.sobel(g, axis=0, mode="reflect")
    mag = np.abs(gx) + np.abs(gy)
    ax, ay = np.abs(gx), np.abs(gy)
    t22, t67 = np.tan(np.pi / 8), np.tan(3 * np.pi / 8)
    p = np.pad(mag, 1)
    c = p[1:-1, 1:-1]
    left, right, up, down = p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]
    ul, ur, dl, dr = p[:-2, :-2], p[:-2, 2:], p[2:, :-2], p[2:, 2:]
    horiz = ay <= ax * t22
    vert = ay >= ax * t67
    same = (gx * gy) > 0                      # gradient along the main diagonal
    keep = np.where(horiz, (c > left) & (c >= right),
           np.where(vert, (c > up) & (c >= down),
           np.where(same, (c > ul) & (c >= dr), (c > ur) & (c >= dl))))
    cand = keep & (mag > lo)
    lab, n = ndimage.label(cand, structure=np.ones((3, 3), bool))
    strong = np.zeros(n + 1, bool)
    strong[np.unique(lab[cand & (mag > hi)])] = True
    strong[0] = False
    return (strong[lab] * 255).astype(np.uint8)


def edges(img, lo=100, hi=200, blur=0.0):
    g = np.asarray(img.convert("L"), dtype=np.float32)
    if blur:
        g = ndimage.gaussian_filter(g, blur)
    e = canny(np.clip(g, 0, 255).round().astype(np.uint8), lo, hi)
    return Image.fromarray(e).convert("RGB")


# ------------------------------------------------------------------------------ samplers

class Sampler:
    def __init__(self):
        self.e = Engine(deterministic=True)
        self.e.pipe.set_progress_bar_config(disable=True)

    @torch.inference_mode()
    def encode(self, image):
        self.e.pipe.unet.to("cpu")
        torch.cuda.empty_cache()
        lat = self.e.encode(image)
        self.e.pipe.vae.to("cpu")
        torch.cuda.empty_cache()
        return lat

    @torch.inference_mode()
    def decode(self, lat):
        vae = self.e.pipe.vae.to("cuda", dtype=torch.float32)
        px = vae.decode(lat.float() / vae.config.scaling_factor).sample
        if not torch.isfinite(px).all():
            raise FloatingPointError("nonfinite VAE output")
        img = self.e.pipe.image_processor.postprocess(px, output_type="pil")[0]
        vae.to("cpu")
        torch.cuda.empty_cache()
        return img


class CNSampler(Sampler):
    def __init__(self):
        super().__init__()
        from diffusers import ControlNetModel
        self.cn = ControlNetModel.from_pretrained(CN_DIR, variant="fp16", torch_dtype=torch.float16,
                                                  local_files_only=True).eval()
        self.cn.requires_grad_(False)

    @torch.inference_mode()
    def embed_long(self, text, negative):
        """SDXL prompt embeddings without the 77-token cut: 75-token chunks, each with BOS/EOS, encoded
        separately and concatenated along the sequence (A1111 / compel style). Pooled from the first chunk."""
        key = ("long", text, negative)
        cache = self.e.cache
        if key in cache:
            return cache[key]
        pipe = self.e.pipe
        pipe.unet.to("cpu")
        toks = (pipe.tokenizer, pipe.tokenizer_2)
        encs = (pipe.text_encoder, pipe.text_encoder_2)
        for enc in encs:
            enc.to("cuda")

        def chunks(tok, s):
            ids = tok(s, add_special_tokens=False).input_ids
            parts = [ids[i:i + 75] for i in range(0, max(len(ids), 1), 75)] or [[]]
            return parts

        def encode(parts_by_tok, n):
            hs, pooled = [], None
            for c in range(n):
                per = []
                for tok, enc, parts in zip(toks, encs, parts_by_tok):
                    body = parts[c] if c < len(parts) else []
                    ids = [tok.bos_token_id] + body + [tok.eos_token_id]
                    ids = ids + [tok.pad_token_id] * (77 - len(ids))
                    out = enc(torch.tensor([ids], device="cuda"), output_hidden_states=True)
                    per.append(out.hidden_states[-2])
                    if enc is pipe.text_encoder_2 and c == 0:
                        pooled = out[0]
                hs.append(torch.cat(per, dim=-1))
            return torch.cat(hs, dim=1), pooled

        pos = [chunks(t, text) for t in toks]
        neg = [chunks(t, negative) for t in toks]
        n = max(len(p) for p in pos + neg)
        pe, pp = encode(pos, n)
        ne, npool = encode(neg, n)
        for enc in encs:
            enc.to("cpu")
        torch.cuda.empty_cache()
        dt = pipe.unet.dtype
        cache[key] = (torch.cat([ne, pe]).to(dt), torch.cat([npool, pp]).to(dt))
        return cache[key]

    @torch.inference_mode()
    def run_cn(self, prompt, negative, seed, known, strength, *, control, cn_scale, cn_end, steps, cfg,
               gain=0.0, sigma=1.5, lock_until=0.75, lock=None, lock_ref=None):
        """SDEdit (scalar or per-pixel strength) + ILVR low-pass lock + ControlNet residuals each step.
        known: (1,4,h,w) latent or None (then strength must be 1). control: PIL RGB line map at full size."""
        e, sch = self.e, self.e.scheduler
        emb, pooled = self.embed_long(prompt, negative)
        sch.set_timesteps(steps, device="cuda")
        T = sch.timesteps
        n = len(T)
        h, w = (known.shape[-2], known.shape[-1]) if known is not None else (SIZE[1] // 8, SIZE[0] // 8)
        shape = (1, 4, h, w)
        noise = torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32).cuda()
        if known is None:
            known = torch.zeros(shape, device="cuda")
            strength = 1.0
        st = torch.as_tensor(strength, dtype=torch.float32, device="cuda").expand(1, 1, h, w)
        first = n - (st * n).round()
        fresh = st >= 1 - 1e-6
        lock = torch.ones(1, 1, h, w, device="cuda") if lock is None else lock
        lock_ref = known if lock_ref is None else lock_ref     # what the low frequencies are pulled toward
        valid = (lock > 0).float()

        def low(z):
            return gaussian_blur(z * valid, sigma) / gaussian_blur(valid, sigma).clamp_min(1e-3)

        ids = e.pipe._get_add_time_ids((h * 8, w * 8), (0, 0), (h * 8, w * 8), emb.dtype,
                                       text_encoder_projection_dim=pooled.shape[-1]).cuda().repeat(2, 1)
        cond = {"text_embeds": pooled, "time_ids": ids}
        ctl = torch.from_numpy(np.asarray(control.resize((w * 8, h * 8)), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        ctl = ctl.to("cuda", torch.float16).expand(2, -1, -1, -1)
        x = noise * sch.init_noise_sigma
        unet = e.pipe.unet.to("cuda")
        cn = self.cn.to("cuda")
        try:
            for i, t in enumerate(T):
                hold = (~fresh) & (first >= i)
                if bool(hold.any()):
                    x = torch.where(hold, sch.add_noise(known, noise, t.reshape(1)), x)
                inp = sch.scale_model_input(x, t).to(unet.dtype).expand(2, -1, -1, -1)
                kw = {}
                if cn_scale > 0 and i < cn_end * n:
                    down, mid = cn(inp, t, encoder_hidden_states=emb, controlnet_cond=ctl,
                                   conditioning_scale=cn_scale, added_cond_kwargs=cond, return_dict=False)
                    kw = {"down_block_additional_residuals": down, "mid_block_additional_residual": mid}
                pred = unet(inp, t, encoder_hidden_states=emb, added_cond_kwargs=cond, return_dict=False,
                            **kw)[0].float()
                un, co = pred.chunk(2)
                x = sch.step(un + cfg * (co - un), t, x, eta=0, return_dict=False)[0]
                if gain and i < lock_until * n:
                    ref = lock_ref if i + 1 == n else sch.add_noise(lock_ref, noise, T[i + 1].reshape(1))
                    x = x + gain * lock * (low(ref) - low(x))
        finally:
            cn.to("cpu")
            unet.to("cpu")
            torch.cuda.empty_cache()
        return x


class TiledSampler(CNSampler):
    @torch.inference_mode()
    def joint(self, known, prompts, origins, *, win, seed, steps, cfg, strength_map, negative,
              control=None, cn_scale=0.0, cn_end=0.8, lock_ref=None, lock_mask=None, gain=0.0, lock_until=0.6,
              sigma=1.5, circular=False):
        """MultiDiffusion over a wide latent: windows (th, tw) at ``origins`` (y, x latent), one prompt each,
        per-pixel SDEdit strength (differential diffusion; 0 = kept), optional per-window ControlNet and a masked
        low-pass lock toward ``lock_ref``. ``circular``: windows, line map and lock wrap around horizontally, so
        the right edge continues into the left edge (the chapel fresco wraps round the room). Windows with nothing to repaint are skipped."""
        e, sch = self.e, self.e.scheduler
        th, tw = win
        h, w = known.shape[-2:]
        H, W = h * 8, w * 8
        sm = strength_map.to("cuda").float()[None, None]
        cols = [(torch.arange(x, x + tw, device="cuda") % w) if circular else torch.arange(x, x + tw, device="cuda")
                for _, x in origins]
        active = [bool(sm[..., y:y + th, c].max() > 0) for (y, _), c in zip(origins, cols)]
        nwin = len(origins)
        per = lambda v: list(v) if isinstance(v, (list, tuple)) else [v] * nwin       # noqa: E731
        negs, cfgs, cns, cnes = per(negative), per(cfg), per(cn_scale), per(cn_end)
        embs = {(p, ng): self.embed_long(p, ng) for p, ng, on in zip(prompts, negs, active) if on}
        sch.set_timesteps(steps, device="cuda")
        T = sch.timesteps
        n = len(T)
        noise = torch.randn(known.shape, generator=torch.Generator("cpu").manual_seed(seed),
                            dtype=torch.float32).cuda()
        first = n - (sm * n).round()                       # strength 0 -> never denoised freely (kept)
        k0 = int(first.min())
        wy = torch.hann_window(th, periodic=False, device="cuda").clamp_min(0.05)
        wx = torch.hann_window(tw, periodic=False, device="cuda").clamp_min(0.05)
        weight = wy[:, None] * wx[None, :]
        cover = torch.zeros(known.shape[-2:], device="cuda")
        for (y, _), c, on in zip(origins, cols, active):
            if on:
                cover[y:y + th, c] += weight
        held = (cover <= 0)[None, None]
        cover = cover.clamp_min(1e-6)
        ctl = None
        if control is not None and max(cns) > 0:
            ctl = torch.from_numpy(np.array(control, dtype=np.uint8)).permute(2, 0, 1)[None]
        lock_ref = known if lock_ref is None else lock_ref
        lm = None if lock_mask is None else lock_mask.to("cuda").float()[None, None]
        blur = (lambda z: cyclic_blur(z, sigma)) if circular else (lambda z: gaussian_blur(z, sigma))
        x = sch.add_noise(known, noise, T[k0].reshape(1)) if k0 > 0 else noise * sch.init_noise_sigma
        unet = e.pipe.unet.to("cuda")
        cn = self.cn.to("cuda") if ctl is not None else None
        try:
            for i in range(k0, n):
                t = T[i]
                late = (first > i) | held
                if bool(late.any()):
                    x = torch.where(late, sch.add_noise(known, noise, t.reshape(1)) if i < n else known, x)
                accum = torch.zeros_like(x)
                for k, ((y, xx), c, p, on) in enumerate(zip(origins, cols, prompts, active)):
                    if not on:
                        continue
                    emb, pooled = embs[(p, negs[k])]
                    ids = e.pipe._get_add_time_ids((H, W), (y * 8, xx * 8), (th * 8, tw * 8), emb.dtype,
                                                   text_encoder_projection_dim=pooled.shape[-1]).cuda().repeat(2, 1)
                    cond = {"text_embeds": pooled, "time_ids": ids}
                    inp = sch.scale_model_input(x[..., y:y + th, c], t).to(unet.dtype).expand(2, -1, -1, -1)
                    kw = {}
                    if ctl is not None and cns[k] > 0 and i < cnes[k] * n:
                        px = ((torch.arange(xx * 8, (xx + tw) * 8) % W) if circular
                              else torch.arange(xx * 8, (xx + tw) * 8))
                        cc = ctl[..., y * 8:(y + th) * 8, :][..., px].to("cuda", torch.float16) / 255.0
                        down, mid = cn(inp, t, encoder_hidden_states=emb, controlnet_cond=cc.expand(2, -1, -1, -1),
                                       conditioning_scale=cns[k], added_cond_kwargs=cond, return_dict=False)
                        kw = {"down_block_additional_residuals": down, "mid_block_additional_residual": mid}
                    out = unet(inp, t, encoder_hidden_states=emb, added_cond_kwargs=cond, return_dict=False,
                               **kw)[0].float()
                    un, co = out.chunk(2)
                    g = un + cfgs[k] * (co - un)
                    accum[..., y:y + th, c] += g * weight
                x = sch.step(accum / cover, t, x, eta=0, return_dict=False)[0]
                if gain and i < lock_until * n:
                    ref = lock_ref if i + 1 == n else sch.add_noise(lock_ref, noise, T[i + 1].reshape(1))
                    d = blur(ref) - blur(x)
                    x = x + gain * (d if lm is None else lm * d)
            x = torch.where(held | (first >= n), known, x)          # kept pixels exactly as they were
        finally:
            if cn is not None:
                cn.to("cpu")
            unet.to("cpu")
            torch.cuda.empty_cache()
        return x

    @torch.inference_mode()
    def encode_cyclic(self, img, pad=256):
        """VAE-encode a loop: wrap-pad horizontally so neither end sees an image border."""
        a = np.asarray(img.convert("RGB"))
        ext = Image.fromarray(np.concatenate([a[:, -pad:], a, a[:, :pad]], axis=1))
        return self.encode(ext)[..., pad // 8:-(pad // 8)]

    @torch.inference_mode()
    def decode_cyclic(self, lat, pad=32):
        ext = torch.cat([lat[..., -pad:], lat, lat[..., :pad]], dim=-1)
        img = self.decode(ext)
        return img.crop((pad * 8, 0, img.width - pad * 8, img.height))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="fetch SDXL Base 1.0 (pinned revision) and check it")
    if ap.parse_args().download:
        fetch()
    print(json.dumps(verify(), indent=1))
