"""Precompute SDXL VAE latents (fp32 VAE, posterior mean x scaling factor) for every stored crop.

Writes <out>.f16 (flat float16 memmap, one row per manifest row) and <out>.json (shape/provenance).
Resumable via <out>.progress.
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

from train import MODEL, read_manifest


def load(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("out", type=Path, help="Output prefix, e.g. data/latents-512")
    cli.add_argument("--batch", type=int, default=16)
    args = cli.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = args.manifest.parent
    rows = read_manifest(args.manifest)
    sizes = {tuple(r.get("size", (512, 512))) for r in rows}
    elements = max(4 * (w // 8) * (h // 8) for w, h in sizes)
    if len({4 * (w // 8) * (h // 8) for w, h in sizes}) != 1:
        raise ValueError(f"All crops must have the same pixel count, got {sizes}")
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    data_path, meta_path, progress_path = (args.out.with_suffix(s) for s in (".f16", ".json", ".progress"))
    start = 0
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["manifest_sha256"] == manifest_sha:
            start = progress["done"]
    mode = "r+" if start and data_path.exists() else "w+"
    latents = np.memmap(data_path, dtype=np.float16, mode=mode, shape=(len(rows), elements))
    vae = AutoencoderKL.from_pretrained(MODEL, subfolder="vae", variant="fp16", torch_dtype=torch.float32, local_files_only=True)
    vae.to("cuda").eval()
    factor = vae.config.scaling_factor
    timer = time.monotonic()
    pool = ThreadPoolExecutor(6)
    # Group consecutive rows of identical size so each GPU batch has one shape.
    index = start
    while index < len(rows):
        size = tuple(rows[index].get("size", (512, 512)))
        end = index
        while end < len(rows) and end - index < args.batch and tuple(rows[end].get("size", (512, 512))) == size:
            end += 1
        images = list(pool.map(load, [root / rows[i]["image"] for i in range(index, end)]))
        for i, image in zip(range(index, end), images):
            if image.shape[1] != size[0] or image.shape[0] != size[1]:
                raise ValueError(f"Row {i} image {image.shape} does not match declared size {size}")
        pixels = torch.from_numpy(np.stack(images)).to("cuda").permute(0, 3, 1, 2).float().div_(127.5).sub_(1)
        mean = vae.encode(pixels).latent_dist.mean * factor
        latents[index:end] = mean.reshape(end - index, -1).half().cpu().numpy()
        index = end
        if index % 2048 < args.batch or index == len(rows):
            latents.flush()
            progress_path.write_text(json.dumps({"manifest_sha256": manifest_sha, "done": index}))
            rate = (index - start) / (time.monotonic() - timer)
            print(f"encoded {index}/{len(rows)} ({rate:.1f} img/s)", flush=True)
    latents.flush()
    meta_path.write_text(json.dumps({
        "manifest": str(args.manifest), "manifest_sha256": manifest_sha, "rows": len(rows), "elements": elements,
        "dtype": "float16", "vae": "SDXL base 1.0 vae, fp32, posterior mean x scaling_factor",
        "scaling_factor": factor, "sizes": sorted(sizes)}, indent=2) + "\n")
    progress_path.write_text(json.dumps({"manifest_sha256": manifest_sha, "done": len(rows)}))
    print("done", meta_path, flush=True)


if __name__ == "__main__":
    main()
