"""Train a fresh SDXL Canny ControlNet with frozen SDXL Base 1.0."""
import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from bitsandbytes.optim import AdamW8bit
from diffusers import ControlNetModel, DDPMScheduler, StableDiffusionXLPipeline
from PIL import Image
from safetensors.torch import save_file
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/stable-diffusion-xl-base-1.0"


def read_manifest(path):
    with path.open() as file:
        rows = [json.loads(line) for line in file]
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def load_base():
    return StableDiffusionXLPipeline.from_pretrained(
        MODEL, variant="fp16", dtype=torch.float16, local_files_only=True,
        use_safetensors=True, add_watermarker=False,
    )


@torch.inference_mode()
def cache_inputs(base, rows, data, size, dtype):
    device = torch.device("cuda")
    base.vae.to(device, dtype=torch.float32)
    for encoder in (base.text_encoder, base.text_encoder_2):
        encoder.to(device, dtype=dtype)
    shape = len(rows), 77, 2048
    tokens = torch.empty(shape, dtype=dtype)
    pooled = torch.empty((len(rows), 1280), dtype=dtype)
    latents = torch.empty((len(rows), 4, size // 8, size // 8), dtype=dtype)
    generator = torch.Generator(device=device).manual_seed(90210)
    batch = 8
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        tensors = []
        for row in chunk:
            with Image.open(data / row["image"]) as image:
                image = image.resize((size, size), Image.Resampling.LANCZOS)
                tensors.append(torch.from_numpy(np.array(image)).permute(2, 0, 1))
        pixels = torch.stack(tensors).to(device, dtype=torch.float32).div_(127.5).sub_(1)
        target = base.vae.encode(pixels).latent_dist.sample(generator=generator)
        result, _, global_text, _ = base.encode_prompt(
            [r["prompt"] for r in chunk], device=device, do_classifier_free_guidance=False,
        )
        stop = start + len(chunk)
        latents[start:stop].copy_(target * base.vae.config.scaling_factor)
        tokens[start:stop].copy_(result)
        pooled[start:stop].copy_(global_text)
        if stop == len(rows) or stop % 512 == 0:
            print(f"encoded {stop}/{len(rows)} inputs", flush=True)
    for component in (base.vae, base.text_encoder, base.text_encoder_2):
        component.to("cpu", dtype=torch.float16)
    torch.cuda.empty_cache()
    return latents, tokens, pooled


def predict(base, controlnet, noisy, t, prompt, pooled, hint, size):
    time_ids = torch.tensor([[size, size, 0, 0, size, size]], device=noisy.device, dtype=prompt.dtype)
    added = {"text_embeds": pooled, "time_ids": time_ids}
    down, mid = controlnet(noisy, t, prompt, controlnet_cond=hint, added_cond_kwargs=added, return_dict=False)
    return base.unet(
        noisy, t, encoder_hidden_states=prompt, added_cond_kwargs=added,
        down_block_additional_residuals=down, mid_block_additional_residual=mid, return_dict=False,
    )[0]


def condition(row, data, size, rng=None):
    with Image.open(data / row["image"]) as image:
        gray = np.asarray(image.convert("L").resize((size, size), Image.Resampling.LANCZOS))
    if rng is None or rng.random() < 0.60:
        low, high = (100, 200)
    else:
        low = rng.randrange(70, 161)
        high = min(255, round(low * 1.9))
    edge = cv2.Canny(gray, low, high)
    return torch.from_numpy(edge).view(1, 1, size, size).expand(1, 3, size, size)


def training_loss(base, model, scheduler, cache, rows, index, data, args, dtype, seed, training):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    randomizer = random.Random(seed) if training else None
    latent, text, pooled = [tensor[index:index + 1].to("cuda") for tensor in cache]
    if randomizer is not None and randomizer.random() < 0.10:
        text = torch.zeros_like(text)
        pooled = torch.zeros_like(pooled)
    hint = condition(rows[index], data, args.size, randomizer).to("cuda", dtype=dtype).div_(255)
    t = torch.randint(scheduler.config.num_train_timesteps, (1,), device="cuda", generator=generator)
    epsilon = torch.randn(latent.shape, device="cuda", dtype=dtype, generator=generator)
    noisy = scheduler.add_noise(latent, epsilon, t)
    with torch.autocast("cuda", dtype=dtype):
        prediction = predict(base, model, noisy, t, text, pooled, hint, args.size)
    return F.mse_loss(prediction.float(), epsilon.float())


@torch.no_grad()
def validate(base, model, scheduler, cache, rows, first, args, dtype):
    model.eval()
    base.unet.eval()
    losses = []
    for index in range(first, len(rows)):
        loss = training_loss(base, model, scheduler, cache, rows, index, args.data, args, dtype, 77000 + index - first, False)
        losses.append(loss.item())
    model.train()
    base.unet.train()
    return sum(losses) / len(losses)


def save_best(model, output):
    directory = output / "best"
    directory.mkdir(exist_ok=True)
    model.save_config(directory)
    state = {key: value.detach().to("cpu", dtype=torch.float16).contiguous() for key, value in model.state_dict().items()}
    temporary = directory / "weights.partial"
    save_file(state, temporary, metadata={"format": "pt"})
    temporary.replace(directory / "diffusion_pytorch_model.fp16.safetensors")


def move_optimizer_state(optimizer, device):
    """Keep Adam moments on CPU between updates to leave room for the next forward pass."""
    moved = {}
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value) and value.device.type != device:
                if id(value) not in moved:
                    moved[id(value)] = value.to(device)
                state[key] = moved[id(value)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--minimum", type=int, default=3000)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--validation", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--profile", choices=("full", "projections"), default="full")
    parser.add_argument("--offload-optimizer", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "CUDA is required"
    assert args.size % 8 == 0 and args.accumulation >= 1
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(190)

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.data / "train.jsonl"
    if args.smoke:
        examples = [{"image": str(p.relative_to(args.data)), "prompt": "an outdoor scene"} for p in sorted((args.data / "images").glob("*.jpg"))[:8]]
        validation = examples[-2:]
        examples = examples[:-2]
        assert len(examples) > 0
        source_hash = "smoke"
    else:
        examples = read_manifest(manifest)
        validation = read_manifest(args.data / "validation.jsonl")[:args.validation]
        source_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rows = examples + validation
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"{len(examples)} training, {len(validation)} validation, {args.size}px, {args.profile}", flush=True)

    base = load_base()
    cache = cache_inputs(base, rows, args.data, args.size, dtype)
    scheduler = DDPMScheduler.from_config(base.scheduler.config)
    assert scheduler.config.prediction_type == "epsilon"
    model = ControlNetModel.from_unet(base.unet)
    base.unet.requires_grad_(False).train().to("cuda", dtype=dtype)
    base.unet.enable_gradient_checkpointing()
    model.train().enable_gradient_checkpointing()
    if args.profile == "projections":
        model.requires_grad_(False).to(dtype=dtype)
        for part in (model.controlnet_cond_embedding, model.controlnet_down_blocks, model.controlnet_mid_block):
            part.float().requires_grad_(True)
    model.to("cuda")
    parameters = [param for param in model.parameters() if param.requires_grad]
    print(f"{sum(param.numel() for param in parameters):,} trainable parameters", flush=True)
    optimizer = AdamW8bit(parameters, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    checkpoint = args.output / "resume.pt"
    settings = {"manifest": source_hash, "size": args.size, "profile": args.profile, "lr": args.lr, "accumulation": args.accumulation}
    first, best, best_step, stale = 1, float("inf"), 0, 0
    if checkpoint.exists() and not args.smoke:
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        if settings != state["settings"]:
            raise ValueError("Resume requires the same dataset and training settings.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if args.offload_optimizer:
            move_optimizer_state(optimizer, "cpu")
        scaler.load_state_dict(state["scaler"])
        first, best, best_step, stale = state["step"] + 1, state["best"], state["best_step"], state["stale"]
        del state
    if first == 1:
        baseline = validate(base, model, scheduler, cache, rows, len(examples), args, dtype)
        print(f"baseline validation loss {baseline:.6f}", flush=True)

    timing = time.monotonic()
    epoch = -1
    for step in range(first, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(args.accumulation):
            seed = 10000 + step * args.accumulation + micro
            current_epoch, offset = divmod((step - 1) * args.accumulation + micro, len(examples))
            if current_epoch != epoch:
                epoch = current_epoch
                order = list(range(len(examples)))
                random.Random(190 + epoch).shuffle(order)
            index = order[offset]
            loss = training_loss(base, model, scheduler, cache, rows, index, args.data, args, dtype, seed, True)
            number = loss.item()
            if not np.isfinite(number):
                raise FloatingPointError(f"Non-finite denoising loss at step {step}")
            scaler.scale(loss / args.accumulation).backward()
            total += number
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=not scaler.is_enabled())
        if args.offload_optimizer:
            move_optimizer_state(optimizer, "cuda")
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if args.offload_optimizer:
            move_optimizer_state(optimizer, "cpu")
        peak = torch.cuda.max_memory_allocated() / 2**30
        if step == first or step % 20 == 0 or args.smoke:
            rate = (time.monotonic() - timing) / (step - first + 1)
            print(f"step {step}/{args.steps} loss={total/args.accumulation:.5f} peak={peak:.2f}GiB {rate:.2f}s/step", flush=True)
        if args.smoke or (step % args.save_every and step not in (100, args.steps)):
            continue
        score = validate(base, model, scheduler, cache, rows, len(examples), args, dtype)
        if score < best:
            stale = 0 if best - score >= 0.0002 else stale + 1
            best, best_step = score, step
            save_best(model, args.output)
        else:
            stale += 1
        entry = {"step": step, "validation_loss": score, "best_step": best_step, "best_loss": best, "stale": stale}
        with (args.output / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(entry) + "\n")
        print(entry, flush=True)
        draft = checkpoint.with_suffix(".partial")
        torch.save({
            **entry, "settings": settings, "best": best,
            "model": {key: value.detach().to("cpu", dtype=torch.float16) for key, value in model.state_dict().items()},
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        }, draft)
        draft.replace(checkpoint)
        gc.collect()
        if step >= args.minimum and stale >= 3:
            print("Validation improvement plateaued over three checkpoints.", flush=True)
            break
    if not args.smoke:
        (args.output / "training-complete.json").write_text(json.dumps({"best_step": best_step, "validation_loss": best, "settings": settings}, indent=2))
        print(f"Selected step {best_step} with validation loss {best:.6f}", flush=True)


if __name__ == "__main__":
    main()
