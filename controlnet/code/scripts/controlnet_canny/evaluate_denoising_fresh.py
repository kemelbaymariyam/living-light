"""Evaluate a Diffusers export on supervised noise prediction without generating images."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import ControlNetModel, DDPMScheduler

from train import load_base, read_manifest
from train_fresh import DTYPE, encode, loss_for


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--size", type=int, default=1024)
    cli.add_argument("--strength", type=float, default=0.65)
    cli.add_argument("--skip", type=int, default=12, help="Skip the prefix used by online checkpoint probes.")
    args = cli.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    manifest = args.data / "validation-native.jsonl"
    rows = read_manifest(manifest)[args.skip:]
    if not rows or args.skip < 0:
        raise ValueError("The requested supervised validation split is empty or invalid.")
    base = load_base()
    cached = encode(base, rows, args.data, args.size)
    base.unet.eval().requires_grad_(False).to("cuda", dtype=DTYPE)
    control = ControlNetModel.from_pretrained(args.checkpoint, variant="fp16", dtype=DTYPE, local_files_only=True)
    control.eval().requires_grad_(False).to("cuda")
    schedule = DDPMScheduler.from_config(base.scheduler.config)
    samples = []
    for index, row in enumerate(rows):
        scores = {}
        seed = 40103 + index
        for probe in ("matched", "rolled", "base"):
            scores[probe] = float(loss_for(
                base, control, schedule, cached, rows, [index], args.size, args.data, [seed], False, probe, args.strength,
            ))
        samples.append({"id": row["id"], "creator_id": row["creator_id"], "seed": seed, "epsilon_mse": scores})
        print(json.dumps(samples[-1]), flush=True)
    means = {label: float(np.mean([s["epsilon_mse"][label] for s in samples])) for label in ("matched", "rolled", "base")}
    deltas = np.array([s["epsilon_mse"]["rolled"] - s["epsilon_mse"]["matched"] for s in samples])
    by_creator = defaultdict(list)
    for sample, delta in zip(samples, deltas, strict=True):
        by_creator[sample["creator_id"]].append(delta)
    sums = np.array([sum(group) for group in by_creator.values()])
    counts = np.array([len(group) for group in by_creator.values()])
    rng = np.random.default_rng(261127)
    indices = rng.integers(len(counts), size=(10_000, len(counts)))
    intervals = np.quantile(sums[indices].sum(axis=1) / counts[indices].sum(axis=1), [0.025, 0.975])
    with (args.checkpoint / "diffusion_pytorch_model.fp16.safetensors").open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    output = {
        "checkpoint": str(args.checkpoint), "weights_sha256": sha, "resolution": args.size, "conditioning_scale": args.strength,
        "validation_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "online_validation_rows_excluded": args.skip, "count": len(samples), "creator_count": len(by_creator),
        "mean_epsilon_mse": means, "rolled_minus_matched": float(deltas.mean()),
        "rolled_minus_matched_creator_bootstrap_95_interval": intervals.tolist(),
        "matched_wins_vs_rolled": int((deltas > 0).sum()),
        "matched_wins_vs_base": sum(s["epsilon_mse"]["matched"] < s["epsilon_mse"]["base"] for s in samples),
        "cases": samples,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "cases"}), flush=True)


if __name__ == "__main__":
    main()
