"""Write an fp16 diffusers export from training/resume.pt (fp32 master weights)."""
import argparse
import json
import time
from pathlib import Path

import torch
from diffusers import ControlNetModel

from train_strong import export

RUN = Path(__file__).resolve().parents[2] / "outputs/controlnet-strong"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--resume", type=Path, default=RUN / "training/resume.pt")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    state = torch.load(args.resume, map_location="cpu", mmap=True, weights_only=False)
    out = args.out or RUN / "checkpoints" / f"step-{state['step']:06d}"
    config = {k: v for k, v in state["config"].items() if not k.startswith("_")}
    control = ControlNetModel.from_config(config)
    info = {"step": state["step"], "images_seen": state["images_seen"], "stage": state["settings"]["stage"],
            "label": "re-exported from resume.pt", "manifest": state["settings"]["manifest"],
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    export(control, out, info, state["model"])
    print(json.dumps({"export": str(out), **info}))


if __name__ == "__main__":
    main()
