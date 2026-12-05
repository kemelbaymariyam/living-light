"""Supplementary (not locked) multi-seed probe: locked guides/prompts/settings, extra seeds, bf16 path.

Reports the locked control score per seed set and its mean/SE for plain SDXL and each given export.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import ControlNetModel

import probes as P
from train import load_base
from train_strong import encode_prompts

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/controlnet-strong"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("exports", nargs="+", help="Export directories, or 'plain' for SDXL without ControlNet")
    cli.add_argument("--seed-offsets", type=int, nargs="+", default=[1000, 2000, 3000])
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    lock = json.loads((RUN / "probes/lock.json").read_text())
    probes = P.load_guides(lock)
    base = load_base()
    for enc in (base.text_encoder, base.text_encoder_2):
        enc.eval().requires_grad_(False).to("cuda", torch.float16)
    prompts = sorted({p["prompt"] for p in probes})
    tokens, pooled = encode_prompts(base, prompts)
    embeds = {q: (tokens[i:i + 1], pooled[i:i + 1]) for i, q in enumerate(prompts)}
    base.text_encoder, base.text_encoder_2 = None, None
    unet = base.unet.to("cuda", torch.bfloat16).eval()
    vae = base.vae.to("cuda", torch.float32).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for export in args.exports:
        control = None
        if export != "plain":
            control = ControlNetModel.from_pretrained(export, variant="fp16", torch_dtype=torch.bfloat16,
                                                      local_files_only=True).to("cuda").eval()
        per_seed, t0 = [], time.monotonic()
        for offset in args.seed_offsets:
            images = {}
            tag = "plain" if export == "plain" else Path(export).name
            (args.out / tag).mkdir(parents=True, exist_ok=True)
            for probe in probes:
                images[probe["name"]] = P.generate(unet, vae, base.scheduler.config, embeds,
                                                   {**probe, "seed": probe["seed"] + offset}, control=control)
                images[probe["name"]].save(args.out / tag / f"{probe['name']}-seed{probe['seed'] + offset}.jpg", quality=95)
            scores = P.score(images, probes)
            per_seed.append({"seed_offset": offset, "control_score": scores["control_score"],
                             "control_by_group": scores["control_by_group"], "cases": scores["cases"]})
            print(json.dumps({"export": export, "seed_offset": offset, "control_score": scores["control_score"],
                              "by_group": scores["control_by_group"]}), flush=True)
        values = np.array([s["control_score"] for s in per_seed])
        groups = {g: float(np.mean([s["control_by_group"][g] for s in per_seed])) for g in per_seed[0]["control_by_group"]}
        results[export] = {"mean": float(values.mean()), "se": float(values.std(ddof=1) / np.sqrt(len(values))),
                           "per_seed": per_seed, "mean_by_group": groups, "seconds": round(time.monotonic() - t0, 1)}
        del control
        torch.cuda.empty_cache()
    (args.out / "seeds.json").write_text(json.dumps({"seed_offsets": args.seed_offsets, "results": results}, indent=2) + "\n")
    for export, r in results.items():
        print(f"{export}: control {r['mean']:+.4f} ± {r['se']:.4f} (SE over {len(args.seed_offsets)} seed sets) {r['mean_by_group']}")


if __name__ == "__main__":
    main()
