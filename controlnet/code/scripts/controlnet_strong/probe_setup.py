"""Build the fixed probe set, generate plain-SDXL baselines (same bf16 path as in-process probes), write lock.json."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

import probes as P
from train import load_base
from train_strong import encode_prompts

ROOT = Path(__file__).resolve().parents[2]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT / "outputs/controlnet-strong")
    cli.add_argument("--guides-only", action="store_true")
    args = cli.parse_args()
    lock_path = args.run / "probes/lock.json"
    if lock_path.exists():
        raise SystemExit(f"{lock_path} exists; the probe set is locked and must not change.")
    probes = P.build_guides(args.run / "probes/guides")
    for p in probes:
        print(p["index"], p["name"], p["size"], p["style"], "other=" + p["other"], "|", p["prompt"])
    if args.guides_only:
        return
    base = load_base()
    for enc in (base.text_encoder, base.text_encoder_2):
        enc.eval().requires_grad_(False).to("cuda", torch.float16)
    prompts = sorted({p["prompt"] for p in probes})
    tokens, pooled = encode_prompts(base, prompts)
    embeds = {q: (tokens[i:i + 1], pooled[i:i + 1]) for i, q in enumerate(prompts)}
    base.text_encoder, base.text_encoder_2 = None, None
    unet = base.unet.to("cuda", torch.bfloat16).eval()
    vae = base.vae.to("cuda", torch.float32).eval()
    out = args.run / "probes/baseline"
    out.mkdir(parents=True, exist_ok=True)
    images = {}
    for p in probes:
        t0 = time.monotonic()
        images[p["name"]] = image = P.generate(unet, vae, base.scheduler.config, embeds, p, control=None)
        image.save(out / f"{p['name']}.png")
        print(f"baseline {p['name']} {time.monotonic() - t0:.1f}s", flush=True)
    scores = P.score(images, probes)
    (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    lock = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": P.SETTINGS, "styles": P.STYLES,
        "precision": "UNet bf16, ControlNet fp32 params under bf16 autocast, VAE fp32 decode",
        "baseline_control_score": scores["control_score"],
        "probes": [{k: v for k, v in p.items() if k != "guide"} | {
            "baseline_path": str((out / f"{p['name']}.png").relative_to(ROOT)),
            "baseline_sha256": hashlib.sha256((out / f"{p['name']}.png").read_bytes()).hexdigest()} for p in probes],
    }
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps({"baseline_control_score": scores["control_score"], "by_group": scores["control_by_group"]}))


if __name__ == "__main__":
    main()
