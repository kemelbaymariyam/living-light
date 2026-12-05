"""Train and resume a fresh SDXL Canny ControlNet at one stage resolution."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from bitsandbytes.optim import AdamW8bit
from diffusers import ControlNetModel, DDPMScheduler
from PIL import Image, ImageOps
from safetensors.torch import save_file
from torch.nn.functional import mse_loss

from train import load_base, move_optimizer_state, read_manifest

DTYPE = torch.bfloat16
THRESHOLDS = ((100, 200), (64, 128), (128, 248), (160, 240))


def transform(path, size):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    scale = size / min(width, height)
    resized = round(width * scale), round(height * scale)
    image = image.resize(resized, Image.Resampling.LANCZOS)
    x, y = (resized[0] - size) // 2, (resized[1] - size) // 2
    rgb = np.asarray(image.crop((x, y, x + size, y + size)))
    return rgb, (height, width, y, x, size, size)


def canny(rgb, thresholds):
    return cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), *thresholds)


@torch.no_grad()
def encode(base, rows, root, size):
    count = len(rows)
    tokens = torch.empty((count, 77, 2048), dtype=DTYPE)
    pooled = torch.empty((count, 1280), dtype=DTYPE)
    latents = torch.empty((count, 4, size // 8, size // 8), dtype=DTYPE)
    times = torch.empty((count, 6), dtype=DTYPE)
    for encoder in (base.text_encoder, base.text_encoder_2):
        encoder.eval().requires_grad_(False).to("cuda", dtype=DTYPE)
    empty, _, empty_pool, _ = base.encode_prompt([""], device="cuda", do_classifier_free_guidance=False)
    for start in range(0, count, 32):
        chunk = rows[start:start + 32]
        end = start + len(chunk)
        emb, _, pool, _ = base.encode_prompt(
            [row["prompt"] for row in chunk], device="cuda", do_classifier_free_guidance=False,
        )
        tokens[start:end].copy_(emb)
        pooled[start:end].copy_(pool)
    for encoder in (base.text_encoder, base.text_encoder_2):
        encoder.to("cpu")
    base.vae.eval().requires_grad_(False).to("cuda", dtype=torch.float32)
    generator = torch.Generator(device="cuda").manual_seed(90210)
    batch = 8 if size <= 512 else 2
    for start in range(0, count, batch):
        chunk = rows[start:start + batch]
        end = start + len(chunk)
        images, conditioning = zip(*(transform(root / row["image"], size) for row in chunk))
        pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to("cuda", dtype=torch.float32)
        target = base.vae.encode(pixels.div_(127.5).sub_(1)).latent_dist.sample(generator=generator)
        latents[start:end].copy_(target * base.vae.config.scaling_factor)
        times[start:end] = torch.tensor(conditioning)
        if end == count or end % 512 == 0:
            print(f"encoded {end}/{count} images at {size}px", flush=True)
    base.vae.to("cpu")
    torch.cuda.empty_cache()
    return latents, tokens, pooled, times, empty, empty_pool


def loss_for(base, control, schedule, cached, rows, indices, size, root, seeds, training, probe=None, control_scale=1.0):
    latents, tokens, pooled, times, empty, empty_pool = cached
    prompts = tokens[indices].to("cuda")
    text_embeds = pooled[indices].to("cuda")
    latent = latents[indices].to("cuda")
    noises, steps, guides = [], [], []
    for offset, (index, seed) in enumerate(zip(indices, seeds)):
        rng = random.Random(seed)
        generator = torch.Generator(device="cuda").manual_seed(seed)
        if training and rng.random() < 0.45:
            prompts[offset].copy_(empty[0])
            text_embeds[offset].copy_(empty_pool[0])
        thresholds = rng.choices(THRESHOLDS, (0.50, 0.20, 0.20, 0.10))[0] if training else THRESHOLDS[0]
        rgb, _ = transform(root / rows[index]["image"], size)
        edge = canny(rgb, thresholds)
        if probe == "rolled":
            edge = np.roll(edge, size // 3, axis=1)
        guides.append(edge)
        steps.append(torch.randint(schedule.config.num_train_timesteps, (1,), device="cuda", generator=generator))
        noises.append(torch.randn(latent[offset].shape, device="cuda", dtype=DTYPE, generator=generator))
    hint = torch.from_numpy(np.stack(guides)).to("cuda", dtype=DTYPE).unsqueeze(1).expand(-1, 3, -1, -1).div(255)
    timesteps, noise = torch.cat(steps), torch.stack(noises)
    noisy = schedule.add_noise(latent, noise, timesteps)
    added = {"text_embeds": text_embeds, "time_ids": times[indices].to("cuda")}
    with torch.autocast("cuda", dtype=DTYPE):
        if probe == "base":
            extra = {}
        else:
            down, mid = control(
                noisy, timesteps, prompts, controlnet_cond=hint, conditioning_scale=control_scale,
                added_cond_kwargs=added, return_dict=False,
            )
            extra = {"down_block_additional_residuals": down, "mid_block_additional_residual": mid}
        predicted = base.unet(noisy, timesteps, prompts, added_cond_kwargs=added, return_dict=False, **extra)[0]
    return mse_loss(predicted.float(), noise.float())


@torch.no_grad()
def validate(base, control, schedule, cached, rows, start, args):
    values = {"matched": [], "rolled": [], "base": []}
    control.eval()
    base.unet.eval()
    for index in range(start, len(rows)):
        for probe in values:
            values[probe].append(float(loss_for(
                base, control, schedule, cached, rows, [index], args.size,
                args.data, [90100 + index - start], False, probe,
            )))
    control.train()
    base.unet.train()
    return {name: sum(scores) / len(scores) for name, scores in values.items()}


def save_checkpoint(path, state):
    temporary = path.with_suffix(".partial")
    torch.save(state, temporary)
    temporary.replace(path)


def export_checkpoint(source, destination):
    state = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    temporary = destination.with_name(destination.name + ".partial")
    temporary.mkdir(parents=True, exist_ok=True)
    (temporary / "config.json").write_text(json.dumps(state["config"], indent=2) + "\n")
    save_file({name: value.to(dtype=torch.float16).contiguous() for name, value in state["model"].items()},
              temporary / "diffusion_pytorch_model.fp16.safetensors", metadata={"format": "pt"})
    (temporary / "training.json").write_text(json.dumps(
        {key: state[key] for key in ("run_id", "step", "phase", "train", "validation", "settings", "denoising_mse")}, indent=2,
    ) + "\n")
    temporary.replace(destination)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--phase", type=int, required=True)
    cli.add_argument("--size", type=int, required=True)
    cli.add_argument("--until", type=int, required=True, help="Last global optimizer step inclusive.")
    cli.add_argument("--train", default="train.jsonl")
    cli.add_argument("--validation", default="validation-native.jsonl")
    cli.add_argument("--validate-count", type=int, default=12)
    cli.add_argument("--limit", type=int, help="Limit training rows for memory and reload smoke tests.")
    cli.add_argument("--batch", type=int, default=1)
    cli.add_argument("--accumulation", type=int, default=2)
    cli.add_argument("--lr", type=float, default=3e-5)
    cli.add_argument("--hint-lr-multiplier", type=float, default=1.0)
    cli.add_argument("--fp32-hint-fusion", action="store_true")
    cli.add_argument("--warmup", type=int, default=100)
    cli.add_argument("--save-every", type=int, default=100)
    cli.add_argument("--optimizer-offload", action="store_true")
    cli.add_argument("--preset", choices=("full", "conditioning"), default="full")
    return cli


def keep_input_fusion_fp32(module):
    # Diffusers adds conv_in and the hint encoder outputs. Preserve both at this sum.
    module.float()
    original = module.forward

    def forward(tensor):
        with torch.autocast("cuda", enabled=False):
            return original(tensor.float())

    module.forward = forward


def separate_hint_parameters(optimizer, control):
    hint = {id(p) for p in control.controlnet_cond_embedding.parameters() if p.requires_grad}
    group = optimizer.param_groups[0]
    hint_params = [p for p in group["params"] if id(p) in hint]
    group["params"] = [p for p in group["params"] if id(p) not in hint]
    optimizer.add_param_group({"params": hint_params, "is_hint": True})


def main(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required.")
    if args.size < 64 or args.size % 64 or min(
        args.batch, args.accumulation, args.save_every, args.validate_count, args.warmup, args.phase, args.until,
    ) <= 0:
        raise ValueError("Image size must be a multiple of 64. Batch, accumulation, checkpoint interval and validation count must be positive.")
    if args.lr <= 0 or args.hint_lr_multiplier <= 0:
        raise ValueError("Learning rates must be positive.")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(261127)
    args.output.mkdir(parents=True, exist_ok=True)
    run_id = str(args.output.resolve())
    checkpoint = args.output / "resume.pt"
    train_file, val_file = args.data / args.train, args.data / args.validation
    settings = {key: getattr(args, key) for key in (
        "size", "batch", "accumulation", "lr", "limit", "optimizer_offload", "preset", "validate_count",
        "hint_lr_multiplier", "warmup", "fp32_hint_fusion",
    )}
    for key, path in (("training", train_file), ("validation", val_file)):
        settings[key] = hashlib.sha256(path.read_bytes()).hexdigest()

    resume = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True) if checkpoint.exists() else None
    first = 1
    if resume:
        if resume["run_id"] != run_id or resume["settings"]["preset"] != args.preset:
            raise ValueError("Only checkpoints from this fresh run and optimizer parameter set can be resumed.")
        saved_settings = {"hint_lr_multiplier": 1.0, "warmup": 100, "fp32_hint_fusion": False, **resume["settings"]}
        if resume["phase"] == args.phase and saved_settings == settings:
            first = resume["phase_first"]
        elif resume["phase"] + 1 == args.phase:
            first = resume["step"] + 1
        else:
            raise ValueError("Resume requires the saved phase and settings or the next consecutive phase.")
    elif args.phase != 1:
        raise ValueError("A fresh run must start at phase 1.")
    initial_step = resume["step"] + 1 if resume else 1
    if initial_step > args.until:
        print(f"Phase {args.phase} already reached step {args.until}", flush=True)
        return

    train = read_manifest(train_file)[:args.limit]
    validation = read_manifest(val_file)[:args.validate_count]
    rows = train + validation
    print(f"phase={args.phase} steps={initial_step}..{args.until} train={len(train)} val={len(validation)} {settings}", flush=True)
    base = load_base()
    base.unet.requires_grad_(False)
    schedule = DDPMScheduler.from_config(base.scheduler.config)
    if schedule.config.prediction_type != "epsilon":
        raise ValueError("Expected SDXL's epsilon prediction objective.")
    cached = encode(base, rows, args.data, args.size)
    control = ControlNetModel.from_unet(base.unet)
    zero_layers = [*control.controlnet_down_blocks, control.controlnet_mid_block, control.controlnet_cond_embedding.conv_out]
    if any(torch.count_nonzero(weight).item() for layer in zero_layers for weight in layer.parameters()):
        raise RuntimeError("ControlNet residual and hint output connections must initialize to zero.")
    print("from_unet verified: residual and hint output weights and biases are zero", flush=True)
    if args.preset == "conditioning":
        control.requires_grad_(False).to(dtype=DTYPE)
        for layer in (control.controlnet_cond_embedding, control.controlnet_down_blocks, control.controlnet_mid_block):
            layer.float().requires_grad_(True)
    control.to("cuda").train()
    if args.fp32_hint_fusion:
        keep_input_fusion_fp32(control.conv_in)
        keep_input_fusion_fp32(control.controlnet_cond_embedding)
    control.enable_gradient_checkpointing()
    base.unet.to("cuda", dtype=DTYPE).train()
    base.unet.enable_gradient_checkpointing()
    parameters = [p for p in control.parameters() if p.requires_grad]
    optimizer = AdamW8bit(parameters, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    if resume:
        control.load_state_dict(resume["model"])
        if len(resume["optimizer"]["param_groups"]) == 2:
            separate_hint_parameters(optimizer, control)
        optimizer.load_state_dict(resume["optimizer"])
        if args.optimizer_offload:
            move_optimizer_state(optimizer, "cpu")
        print(f"reloaded adapter and optimizer at step {resume['step']}", flush=True)
        del resume
    if args.hint_lr_multiplier != 1 and len(optimizer.param_groups) == 1:
        separate_hint_parameters(optimizer, control)
    print(f"trainable_parameters={sum(p.numel() for p in parameters):,}", flush=True)

    timing = time.monotonic()
    epoch = -1
    for step in range(initial_step, args.until + 1):
        warmup = min(1.0, (step - first + 1) / (10 if args.limit else args.warmup))
        for group in optimizer.param_groups:
            factor = args.hint_lr_multiplier if group.get("is_hint") else 1.0
            group["lr"] = args.lr * warmup * factor
        total = 0.0
        for micro in range(args.accumulation):
            indices, seeds = [], []
            for sample in range(args.batch):
                position = ((step - first) * args.accumulation + micro) * args.batch + sample
                current_epoch, offset = divmod(position, len(train))
                if current_epoch != epoch:
                    epoch = current_epoch
                    order = list(range(len(train)))
                    random.Random(261127 + 1009 * args.phase + epoch).shuffle(order)
                indices.append(order[offset])
                seeds.append(261127 + 991 * args.phase + position)
            loss = loss_for(base, control, schedule, cached, rows, indices, args.size, args.data, seeds, True)
            total += float(loss.detach())
            (loss / args.accumulation).backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        if args.optimizer_offload:
            move_optimizer_state(optimizer, "cuda")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if args.optimizer_offload:
            move_optimizer_state(optimizer, "cpu")
        if step == initial_step or step % 20 == 0 or args.limit:
            peak = torch.cuda.max_memory_allocated() / 2**30
            elapsed = (time.monotonic() - timing) / (step - initial_step + 1)
            print(f"step={step} train_mse={total / args.accumulation:.5f} peak={peak:.2f}GiB seconds/update={elapsed:.2f}", flush=True)
        if step % args.save_every == 0 or step == args.until:
            scores = validate(base, control, schedule, cached, rows, len(train), args)
            if not all(math.isfinite(value) for value in [total, *scores.values()]):
                raise FloatingPointError(f"Non-finite loss at step {step}: {scores}")
            result = {"step": step, "phase": args.phase, "size": args.size, "denoising_mse": scores}
            save_checkpoint(checkpoint, {
                **result, "phase_first": first, "settings": settings, "run_id": run_id,
                "model": {name: p.detach().cpu() for name, p in control.state_dict().items()},
                "config": dict(control.config), "optimizer": optimizer.state_dict(),
                "train": str(train_file), "validation": str(val_file),
            })
            with (args.output / "denoising.jsonl").open("a") as stream:
                stream.write(json.dumps(result) + "\n")
            print(result, flush=True)


if __name__ == "__main__":
    main(parser().parse_args())
