"""Copy a chosen fp16 export to outputs/controlnet-strong/checkpoint/ with training.json, and verify it loads."""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch
from diffusers import ControlNetModel

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/controlnet-strong"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("export", type=Path)
    cli.add_argument("--reason", required=True)
    args = cli.parse_args()
    target = RUN / "checkpoint"
    temporary = RUN / "checkpoint.partial"
    shutil.rmtree(temporary, ignore_errors=True)
    shutil.copytree(args.export, temporary, copy_function=os.link)  # hardlinks: no extra disk
    (temporary / "training.json").unlink()  # never write through a hardlink into the source export
    info = json.loads((args.export / "training.json").read_text())
    history = json.loads((RUN / "probes/history.json").read_text())
    weights = temporary / "diffusion_pytorch_model.fp16.safetensors"
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    info.update({
        "selected_from": str(args.export), "selection_reason": args.reason, "weights_sha256": digest,
        "finalized_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_model": "models/stable-diffusion-xl-base-1.0 (stabilityai/stable-diffusion-xl-base-1.0)",
        "probe_history": [{k: h[k] for k in ("step", "images_seen", "control_score", "control_by_group")} for h in history],
        "recipe": "see outputs/controlnet-strong/README.md",
    })
    (temporary / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    shutil.rmtree(target, ignore_errors=True)
    temporary.replace(target)
    model = ControlNetModel.from_pretrained(target, variant="fp16", torch_dtype=torch.float16, local_files_only=True)
    print(json.dumps({"checkpoint": str(target), "loaded_parameters": sum(p.numel() for p in model.parameters()),
                      "dtype": str(next(model.parameters()).dtype), "weights_sha256": digest}))


if __name__ == "__main__":
    main()
