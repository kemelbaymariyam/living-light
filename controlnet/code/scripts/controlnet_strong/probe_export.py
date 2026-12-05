"""Run the locked probe set on an fp16 export through kaist_style_generator.py (the deliverable fp16 path)."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import kaist_style_generator as K  # noqa: E402
import probes as P  # noqa: E402


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--run", type=Path, default=ROOT / "outputs/controlnet-strong")
    cli.add_argument("--strength", type=float, default=P.SETTINGS["conditioning_scale"])
    args = cli.parse_args()
    lock = json.loads((args.run / "probes/lock.json").read_text())
    probes = P.load_guides(lock)
    args.output.mkdir(parents=True, exist_ok=True)
    pipe = K.load_pipeline(args.checkpoint)
    torch.cuda.reset_peak_memory_stats()
    outputs, t0 = {}, time.monotonic()
    for probe in probes:
        guide = Image.fromarray(probe["guide"]).convert("RGB")
        image = K.generate(pipe, guide, probe["prompt"], probe["seed"], P.SETTINGS["steps"], P.SETTINGS["cfg"],
                           args.strength, P.SETTINGS["control_guidance_end"])
        image.save(args.output / f"{probe['name']}.jpg", quality=95)
        outputs[probe["name"]] = image
    scores = P.score(outputs, probes)
    baselines = {p["name"]: Image.open(ROOT / p["baseline_path"]).convert("RGB") for p in probes}
    base = json.loads((args.run / "probes/baseline/scores.json").read_text())["control_score"]
    title = (f"fp16 export {args.checkpoint.name} strength {args.strength}: control={scores['control_score']:+.4f} "
             f"(plain SDXL bf16 baseline {base:+.4f})  guide | plain SDXL | ControlNet")
    P.contact_sheet(probes, baselines, outputs, args.output / "contact_sheet.png", title)
    result = {"checkpoint": str(args.checkpoint), "strength": args.strength, "precision": "fp16 (kaist_style_generator)",
              "control_score": scores["control_score"], "control_by_group": scores["control_by_group"],
              "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
              "seconds": round(time.monotonic() - t0, 1), "cases": scores["cases"]}
    (args.output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))


if __name__ == "__main__":
    main()
