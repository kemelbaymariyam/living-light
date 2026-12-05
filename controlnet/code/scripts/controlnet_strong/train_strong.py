"""Train a full SDXL line/sketch ControlNet with cached VAE latents and text embeddings.

Classical conditions (Canny / XDoG / sketch-like) are computed on the fly in DataLoader workers.
The main process only does GPU work. Resumable from <output>/training/resume.pt.
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from bitsandbytes.optim import AdamW8bit, PagedAdamW8bit
from diffusers import ControlNetModel, DDPMScheduler
from PIL import Image
from safetensors.torch import save_file
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, Sampler

import probes as P
from strong_data import Conditions, worker_init
from train import load_base, read_manifest

DTYPE = torch.bfloat16
ROOT = Path(__file__).resolve().parents[2]
GiB = 2 ** 30


# ----------------------------------------------------------------------------------------------- data
class Stream(Sampler):
    """Infinite deterministic stream of single-size micro-batches, resumable at a micro-batch position."""

    def __init__(self, sizes, batch, start, seed):
        self.batch, self.start, self.seed = batch, start, seed
        buckets = {}
        for index, size in enumerate(sizes):
            buckets.setdefault(tuple(size), []).append(index)
        self.buckets = [np.asarray(v) for _, v in sorted(buckets.items())]
        self.per_epoch = sum(len(b) // batch for b in self.buckets)
        if self.per_epoch == 0:
            raise ValueError("Manifest is smaller than one micro-batch.")
        self.epoch, self.batches = None, None

    def _epoch(self, epoch):
        if self.epoch != epoch:
            rng = np.random.default_rng([self.seed, epoch])
            batches = []
            for bucket in self.buckets:
                order = rng.permutation(bucket)
                batches += [order[i:i + self.batch] for i in range(0, len(order) - self.batch + 1, self.batch)]
            self.batches = [batches[i] for i in rng.permutation(len(batches))]
            self.epoch = epoch
        return self.batches

    def batch_at(self, position):
        epoch, offset = divmod(position, self.per_epoch)
        rows = self._epoch(epoch)[offset]
        return [(int(row), int((self.seed * 1_000_003 + position * 64 + j) % 2 ** 62)) for j, row in enumerate(rows)]

    def __iter__(self):
        position = self.start
        while True:
            yield self.batch_at(position)
            position += 1

    def __len__(self):
        return 2 ** 62


def dropout(seed, probability):
    return np.random.default_rng([seed, 17]).random() < probability


# ------------------------------------------------------------------------------------------ optimizer
class StateOffload:
    """Keep Adam states in pinned CPU buffers between updates (copied with non_blocking transfers)."""

    def __init__(self, optimizer):
        self.optimizer, self.buffers = optimizer, {}

    def to_cpu(self):
        for param, state in self.optimizer.state.items():
            for key, value in state.items():
                if torch.is_tensor(value) and value.is_cuda:
                    buffer = self.buffers.get((id(param), key))
                    if buffer is None or buffer.shape != value.shape or buffer.dtype != value.dtype:
                        buffer = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                        self.buffers[(id(param), key)] = buffer
                    buffer.copy_(value, non_blocking=True)
                    state[key] = buffer
        torch.cuda.synchronize()

    def to_gpu(self):
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and not value.is_cuda:
                    state[key] = value.to("cuda", non_blocking=True)


class ChunkedOptimizer:
    """Several AdamW8bit instances over disjoint parameter chunks (identical per-parameter math).

    With offload, each chunk's states live in pinned CPU memory and visit the GPU only for that chunk's step;
    so the step needs ~1/chunks of the state memory on the GPU.
    """

    def __init__(self, parameters, chunks, factory, offload):
        total = sum(p.numel() for p in parameters)
        groups, current, size = [], [], 0
        for p in parameters:
            current.append(p)
            size += p.numel()
            if size >= total / chunks and len(groups) < chunks - 1:
                groups.append(current)
                current, size = [], 0
        if current:
            groups.append(current)
        self.optimizers = [factory(group) for group in groups]
        self.offloads = [StateOffload(o) for o in self.optimizers] if offload else [None] * len(self.optimizers)
        self.param_groups = [g for o in self.optimizers for g in o.param_groups]

    def step(self):
        for optimizer, offload in zip(self.optimizers, self.offloads):
            if offload:
                offload.to_gpu()
            optimizer.step()
            if offload:
                offload.to_cpu()

    def zero_grad(self, set_to_none=True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def to_cpu(self):
        for offload in self.offloads:
            if offload:
                offload.to_cpu()

    def state_dict(self):
        return {"chunks": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state):
        if len(state["chunks"]) != len(self.optimizers):
            raise ValueError("Optimizer chunk count differs from resume.pt")
        for optimizer, chunk in zip(self.optimizers, state["chunks"]):
            optimizer.load_state_dict(chunk)


class MasterOffload:
    """bf16 ControlNet on the GPU; fp32 master weights and 8-bit Adam states in pinned CPU memory.

    Per chunk: master + states -> GPU, AdamW8bit step with fp32 grads (from the bf16 grad buffer),
    bf16 model params <- master, master + states -> CPU. Frees ~4.7 GiB of GPU memory for activations.
    """

    def __init__(self, named_params, chunks, factory):
        self.names = [name for name, _ in named_params]
        self.model_params = [param for _, param in named_params]
        self.masters = [torch.nn.Parameter(param.detach().to("cpu", torch.float32).pin_memory())
                        for param in self.model_params]
        self.chunked = ChunkedOptimizer(self.masters, chunks, factory, offload=True)
        self.param_groups = self.chunked.param_groups
        self.optimizers = self.chunked.optimizers
        self.model_of = {id(m): p for m, p in zip(self.masters, self.model_params)}

    def step(self):
        for optimizer, offload in zip(self.chunked.optimizers, self.chunked.offloads):
            offload.to_gpu()
            chunk = [m for group in optimizer.param_groups for m in group["params"]]
            buffers = []
            for master in chunk:
                buffers.append(master.data)
                master.data = master.data.to("cuda", non_blocking=True)
                master.grad = self.model_of[id(master)].grad.float()
            optimizer.step()
            for master, buffer in zip(chunk, buffers):
                self.model_of[id(master)].data.copy_(master.data)
                buffer.copy_(master.data, non_blocking=True)
                master.data = buffer
                master.grad = None
            offload.to_cpu()

    def zero_grad(self, set_to_none=True):
        pass

    def to_cpu(self):
        self.chunked.to_cpu()

    def master_state(self):
        return {name: master.data for name, master in zip(self.names, self.masters)}

    def state_dict(self):
        return self.chunked.state_dict()

    def load_state_dict(self, state):
        self.chunked.load_state_dict(state)


# ------------------------------------------------------------------------------------------- helpers
def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def atomic_torch_save(obj, path):
    temporary = path.with_name(path.name + ".partial")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def export(control, directory, info, weights=None):
    temporary = directory.with_name(directory.name + ".partial")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    (temporary / "config.json").write_text(json.dumps(dict(control.config), indent=2, default=str) + "\n")
    weights = weights if weights is not None else control.state_dict()
    state = {k: v.detach().to("cpu", torch.float16).contiguous() for k, v in weights.items()}
    save_file(state, temporary / "diffusion_pytorch_model.fp16.safetensors", metadata={"format": "pt"})
    (temporary / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    shutil.rmtree(directory, ignore_errors=True)
    os.replace(temporary, directory)


@torch.no_grad()
def encode_prompts(base, prompts, batch=64):
    """Return fp16 tensors tokens[N,77,2048], pooled[N,1280] for a list of prompts (GPU text encoders)."""
    tokens = torch.empty((len(prompts), 77, 2048), dtype=torch.float16)
    pooled = torch.empty((len(prompts), 1280), dtype=torch.float16)
    for start in range(0, len(prompts), batch):
        emb, _, pool, _ = base.encode_prompt(prompts[start:start + batch], device="cuda",
                                             do_classifier_free_guidance=False)
        tokens[start:start + len(emb)].copy_(emb)
        pooled[start:start + len(emb)].copy_(pool)
        if (start // batch) % 100 == 0:
            print(f"text {start + len(emb)}/{len(prompts)}", flush=True)
    return tokens, pooled


def sample_timesteps(count, total, generator, cubic_fraction):
    uniform = torch.rand(count, device="cuda", generator=generator)
    biased = 1.0 - torch.rand(count, device="cuda", generator=generator) ** 3
    pick = torch.rand(count, device="cuda", generator=generator) < cubic_fraction
    return (torch.where(pick, biased, uniform) * total).long().clamp_(0, total - 1)


# ---------------------------------------------------------------------------------------------- main
def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT / "outputs/controlnet-strong")
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--latents", type=Path, required=True, help="Prefix of encode_latents.py output")
    cli.add_argument("--stage", type=int, default=1)
    cli.add_argument("--init", type=Path, default=ROOT / "outputs/controlnet-canny-fresh/checkpoint")
    cli.add_argument("--micro-batch", type=int, default=4)
    cli.add_argument("--accumulation", type=int, default=4)
    cli.add_argument("--lr", type=float, default=1e-5)
    cli.add_argument("--warmup", type=int, default=500)
    cli.add_argument("--weight-decay", type=float, default=0.01)
    cli.add_argument("--prompt-dropout", type=float, default=0.5)
    cli.add_argument("--cubic-timesteps", type=float, default=0.5,
                     help="Fraction of samples with T2I-Adapter cubic (high-noise-biased) timesteps; rest uniform.")
    cli.add_argument("--until-images", type=int, required=True, help="Stop when total images seen reaches this.")
    cli.add_argument("--probe-every", type=int, default=8000, help="Images between probes/exports.")
    cli.add_argument("--resume-every", type=int, default=1000, help="Updates between resume.pt writes.")
    cli.add_argument("--optimizer", choices=("offload", "paged", "gpu"), default="offload")
    cli.add_argument("--optimizer-chunks", type=int, default=8)
    cli.add_argument("--precision", choices=("fp32-gpu", "bf16-cpu-master"), default="bf16-cpu-master",
                     help="fp32-gpu: fp32 ControlNet + fp32 grads on GPU (autocast); bf16-cpu-master: bf16 GPU "
                          "copy, bf16 grads, fp32 master weights on CPU.")
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--prefetch", type=int, default=4)
    cli.add_argument("--limit", type=int, help="Use only the first N manifest rows (smoke tests).")
    cli.add_argument("--no-probes", action="store_true")
    cli.add_argument("--keep-exports", type=int, default=2)
    cli.add_argument("--no-keep-best", action="store_true",
                     help="Do not retain the best-scoring export (exports named in checkpoints/PROTECTED.txt are always kept).")
    cli.add_argument("--training-dir", type=Path, help="Override <run>/training (smoke tests).")
    cli.add_argument("--max-updates", type=int, help="Stop after this many updates in this process (benchmarks).")
    cli.add_argument("--seed", type=int, default=261127)
    cli.add_argument("--log-every", type=int, default=20)
    cli.add_argument("--no-save", action="store_true", help="Benchmarks: never write resume.pt.")
    cli.add_argument("--export-best-only", action="store_true",
                     help="Write an fp16 export only when a probe beats every earlier probe of this run (old best deleted).")
    cli.add_argument("--skip-start-probe", action="store_true", help="No probe/export of the initial weights.")
    cli.add_argument("--nonatomic-resume-fallback", action="store_true",
                     help="If the disk cannot hold two resume.pt copies, delete the old one first (logged).")
    return cli


class Trainer:
    def __init__(self, args):
        self.args = args
        self.stop_requested = False
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sig, self.request_stop)

    def allocate_grads(self):
        """One contiguous fp32 gradient buffer; parameter .grad tensors are views (no per-update allocation)."""
        self.flat_grad = torch.zeros(sum(p.numel() for p in self.parameters), dtype=self.grad_dtype, device="cuda")
        offset = 0
        for p in self.parameters:
            p.grad = self.flat_grad[offset:offset + p.numel()].view_as(p)
            offset += p.numel()

    def release_grads(self):
        for p in self.parameters:
            p.grad = None
        self.flat_grad = None
        torch.cuda.empty_cache()

    def request_stop(self, signum, _frame):
        print(f"signal {signum}: will save resume.pt after this update and exit", flush=True)
        self.stop_requested = True

    def run(self):
        args = self.args
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        training = args.training_dir or args.run / "training"
        training.mkdir(parents=True, exist_ok=True)
        self.training = training
        resume_path = training / "resume.pt"
        data_root = args.manifest.parent
        rows = read_manifest(args.manifest)[:args.limit]
        manifest_sha = sha256(args.manifest)
        meta = json.loads(args.latents.with_suffix(".json").read_text())
        if meta["manifest_sha256"] != manifest_sha:
            raise ValueError("Latent cache was built from a different manifest.")
        sizes = [tuple(r.get("size", (512, 512))) for r in rows]
        latents = torch.from_numpy(np.array(np.memmap(args.latents.with_suffix(".f16"), dtype=np.float16, mode="r",
                                                      shape=(meta["rows"], meta["elements"]))[:len(rows)]))
        time_ids = torch.tensor([[*r["orig_size"], *r["crop_top_left"], s[1], s[0]] for r, s in zip(rows, sizes)],
                                dtype=torch.float32)
        data_sig = {"manifest": str(args.manifest), "manifest_sha256": manifest_sha, "rows": len(rows)}
        settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}

        resume = torch.load(resume_path, map_location="cpu", mmap=True, weights_only=False) if resume_path.exists() else None
        step, images_seen, position, history = 0, 0, 0, []
        if resume:
            step, images_seen, history = resume["step"], resume["images_seen"], resume["history"]
            same_data = resume["data"] == data_sig and resume["micro_batch"] == args.micro_batch
            position = resume["position"] if same_data else 0
            print(f"resume: step={step} images_seen={images_seen} position={position} same_data={same_data}", flush=True)
        same_stream = bool(resume) and resume["data"] == data_sig and resume["micro_batch"] == args.micro_batch
        stream_seed = resume["stream_seed"] if same_stream else args.seed + 7919 * args.stage + step
        print(f"rows={len(rows)} sizes={sorted(set(sizes))} settings={json.dumps(settings)}", flush=True)

        # ---- models: text first (GPU), then UNet + ControlNet
        base = load_base()
        base.unet.requires_grad_(False)
        for enc in (base.text_encoder, base.text_encoder_2):
            enc.eval().requires_grad_(False).to("cuda", torch.float16)
        timer = time.monotonic()
        prompts = [r["prompt"] for r in rows]
        tokens, pooled = encode_prompts(base, prompts)
        empty_tokens, empty_pooled = encode_prompts(base, [""])
        lock = None if args.no_probes else json.loads((args.run / "probes/lock.json").read_text())
        probe_embeds = {}
        if lock:
            probe_prompts = sorted({p["prompt"] for p in lock["probes"]})
            t, pp = encode_prompts(base, probe_prompts)
            probe_embeds = {p: (t[i:i + 1], pp[i:i + 1]) for i, p in enumerate(probe_prompts)}
        base.text_encoder, base.text_encoder_2 = None, None
        torch.cuda.empty_cache()
        print(f"text embeddings cached in RAM: {tokens.numel() * 2 / 1e9:.1f} GB in {time.monotonic() - timer:.0f}s",
              flush=True)
        vae = base.vae.to(dtype=torch.float32).eval().requires_grad_(False)
        unet = base.unet.to("cuda", DTYPE)
        unet.enable_gradient_checkpointing()
        unet.train()
        schedule = DDPMScheduler.from_config(base.scheduler.config)
        scheduler_config = base.scheduler.config
        if args.init.name == "from_unet":
            control = ControlNetModel.from_unet(unet).to(torch.float32)
        else:
            control = ControlNetModel.from_pretrained(args.init, variant="fp16", torch_dtype=torch.float32,
                                                      local_files_only=True)
        if resume:
            control.load_state_dict(resume["model"])
        Optim = PagedAdamW8bit if args.optimizer == "paged" else AdamW8bit
        factory = lambda group: Optim(group, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)  # noqa: E731
        if args.precision == "bf16-cpu-master":
            if list(control.buffers()):
                raise ValueError("Unexpected ControlNet buffers; master_state() covers parameters only.")
            optimizer = MasterOffload(list(control.named_parameters()), args.optimizer_chunks, factory)
            control.to("cuda", DTYPE)
            optimizer.model_params = list(control.parameters())
            optimizer.model_of = {id(m): p for m, p in zip(optimizer.masters, optimizer.model_params)}
            self.grad_dtype = DTYPE
        else:
            control.to("cuda")
            optimizer = ChunkedOptimizer(
                [p for p in control.parameters() if p.requires_grad],
                args.optimizer_chunks if args.optimizer == "offload" else 1, factory,
                offload=args.optimizer == "offload")
            self.grad_dtype = torch.float32
        control.train()
        control.enable_gradient_checkpointing()
        del base
        processors = {type(p).__name__ for p in unet.attn_processors.values()}
        print(f"attention processors: {processors}", flush=True)
        parameters = [p for p in control.parameters() if p.requires_grad]
        self.parameters = parameters
        print(f"trainable_parameters={sum(p.numel() for p in parameters):,} precision={args.precision} "
              f"optimizer={args.optimizer} chunks={len(optimizer.optimizers)}", flush=True)
        if resume:
            optimizer.load_state_dict(resume["optimizer"])
            optimizer.to_cpu()
            random.setstate(resume["rng"]["python"])
            np.random.set_state(resume["rng"]["numpy"])
            torch.set_rng_state(resume["rng"]["torch"])
            del resume
            torch.cuda.empty_cache()
        self.ctx = dict(unet=unet, vae=vae, control=control, scheduler_config=scheduler_config, lock=lock,
                        probe_embeds=probe_embeds, optimizer=optimizer)

        # ---- data
        dataset = Conditions(data_root, [r["image"] for r in rows])
        stream = Stream(sizes, args.micro_batch, position, stream_seed)
        loader = DataLoader(dataset, batch_sampler=stream, num_workers=args.workers, pin_memory=True,
                            prefetch_factor=args.prefetch, persistent_workers=True, worker_init_fn=worker_init,
                            multiprocessing_context="fork")
        batches = iter(loader)
        per_update = args.micro_batch * args.accumulation

        def save_resume(reason):
            if args.no_save:
                return
            needed = 8.0  # resume.pt is ~7.55 GB and is written as resume.pt.partial before the atomic rename
            if free_gb(training) < needed:
                self.prune_exports(force_min=True)
            if free_gb(training) < needed:
                # The current weights are about to be in resume.pt; the best export is kept regardless.
                self.prune_exports(best_only=True)
            if free_gb(training) < needed and args.nonatomic_resume_fallback and resume_path.exists() \
                    and free_gb(training) + resume_path.stat().st_size / 1e9 >= needed:
                print(f"WARNING: {free_gb(training):.1f} GB free; deleting old resume.pt before writing (non-atomic)",
                      flush=True)
                resume_path.unlink()
            if free_gb(training) < needed:
                print(f"WARNING: only {free_gb(training):.1f} GB free; resume.pt NOT written ({reason})", flush=True)
                return
            t0 = time.monotonic()
            state = {
                "step": step, "images_seen": images_seen, "position": position, "stream_seed": stream_seed,
                "micro_batch": args.micro_batch, "data": data_sig, "history": history, "settings": settings,
                "model": optimizer.master_state() if isinstance(optimizer, MasterOffload)
                else {k: v.detach().cpu() for k, v in control.state_dict().items()},
                "optimizer": optimizer.state_dict(), "config": json.loads(json.dumps(dict(control.config), default=str)),
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
            }
            atomic_torch_save(state, resume_path)
            del state
            print(f"resume.pt written at step={step} images_seen={images_seen} ({reason}, "
                  f"{time.monotonic() - t0:.0f}s, free {free_gb(training):.1f} GB)", flush=True)

        self.save_resume = save_resume
        if not args.no_probes and not history and step == 0 and not args.skip_start_probe:
            history.append(self.probe(step, images_seen, label="start"))
        self.allocate_grads()
        next_probe = (images_seen // args.probe_every + 1) * args.probe_every
        metrics_path = training / "metrics.jsonl"
        window = deque(maxlen=20)
        util = deque(maxlen=200)
        torch.cuda.reset_peak_memory_stats()
        updates_this_process = 0
        print(f"training from step {step + 1}, images_seen={images_seen}, until {args.until_images}", flush=True)
        while images_seen < args.until_images:
            t_update = time.monotonic()
            step += 1
            lr = args.lr * min(1.0, step / args.warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr
            total = torch.zeros((), device="cuda")
            timing = os.environ.get("TIMING") == "1"
            marks = {"data": 0.0, "compute": 0.0}
            for micro in range(args.accumulation):
                if timing:
                    torch.cuda.synchronize()
                    t_data = time.monotonic()
                index, seeds, cond = next(batches)
                if timing:
                    marks["data"] += time.monotonic() - t_data
                    t_compute = time.monotonic()
                generator = torch.Generator(device="cuda").manual_seed(stream_seed * 7 + position)
                position += 1
                drop = torch.tensor([dropout(int(s), args.prompt_dropout) for s in seeds])
                tok = tokens[index].clone()
                pool = pooled[index].clone()
                tok[drop] = empty_tokens[0]
                pool[drop] = empty_pooled[0]
                b = len(index)
                w, h = sizes[int(index[0])]
                latent = latents[index].view(b, 4, h // 8, w // 8).to("cuda", non_blocking=True).float()
                hint = cond.to("cuda", non_blocking=True).unsqueeze(1).expand(-1, 3, -1, -1).to(DTYPE).div_(255)
                tok = tok.to("cuda", non_blocking=True)
                pool = pool.to("cuda", non_blocking=True)
                added = {"text_embeds": pool, "time_ids": time_ids[index].to("cuda", non_blocking=True)}
                noise = torch.randn(latent.shape, device="cuda", generator=generator)
                timesteps = sample_timesteps(b, schedule.config.num_train_timesteps, generator, args.cubic_timesteps)
                noisy = schedule.add_noise(latent, noise, timesteps)
                # cache_enabled=False: no persistent bf16 copy of the fp32 ControlNet (2.3 GiB); checkpointed
                # blocks recast weights on recompute anyway.
                with torch.autocast("cuda", dtype=DTYPE, cache_enabled=False):
                    down, mid = control(noisy, timesteps, tok, controlnet_cond=hint, added_cond_kwargs=added,
                                        return_dict=False)
                    predicted = unet(noisy, timesteps, tok, added_cond_kwargs=added,
                                     down_block_additional_residuals=down, mid_block_additional_residual=mid,
                                     return_dict=False)[0]
                loss = mse_loss(predicted.float(), noise)
                (loss / args.accumulation).backward()
                total += loss.detach()
                if timing:
                    torch.cuda.synchronize()
                    marks["compute"] += time.monotonic() - t_compute
                try:
                    util.append(torch.cuda.utilization())
                except Exception:  # noqa: BLE001 - NVML may be unavailable on some vGPU drivers
                    pass
            # Global-norm clipping at 1.0 without a host sync.
            norm = self.flat_grad.norm().float()
            grad_norm = float(norm)
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient norm at step {step}; weights not updated")
            if grad_norm > 1.0:
                self.flat_grad.mul_(1.0 / (grad_norm + 1e-6))
            t_opt = time.monotonic()
            optimizer.step()
            self.flat_grad.zero_()
            if timing:
                torch.cuda.synchronize()
                marks["optimizer"] = time.monotonic() - t_opt
                print(json.dumps({"timing_step": step, **{k: round(v, 3) for k, v in marks.items()}}), flush=True)
            images_seen += per_update
            updates_this_process += 1
            window.append(time.monotonic() - t_update)
            if step % args.log_every == 0 or updates_this_process <= 3:
                seconds = sum(window) / len(window)
                total = float(total)
                if not math.isfinite(total):
                    raise FloatingPointError(f"non-finite loss/grad at step {step}: loss={total} grad={grad_norm}")
                record = {"step": step, "images_seen": images_seen, "loss": round(total / args.accumulation, 5),
                          "grad_norm": round(grad_norm, 4), "lr": lr, "s_per_update": round(seconds, 3),
                          "images_per_s": round(per_update / seconds, 3),
                          "peak_gib": round(torch.cuda.max_memory_allocated() / GiB, 2),
                          "reserved_gib": round(torch.cuda.max_memory_reserved() / GiB, 2),
                          "gpu_util_mean": round(float(np.mean(util)), 1) if util else None,
                          "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                print(json.dumps(record), flush=True)
                with metrics_path.open("a") as stream_out:
                    stream_out.write(json.dumps(record) + "\n")
            done = images_seen >= args.until_images
            limit = args.max_updates is not None and updates_this_process >= args.max_updates
            if not args.no_probes and (images_seen >= next_probe or done):
                history.append(self.probe(step, images_seen))
                next_probe = (images_seen // args.probe_every + 1) * args.probe_every
                if done:  # protect the stage-final export *before* the final resume write may prune exports
                    protected_file = args.run / "checkpoints/PROTECTED.txt"
                    names = set(protected_file.read_text().split()) if protected_file.exists() else set()
                    names.add(f"step-{step:06d}")
                    protected_file.write_text("\n".join(sorted(names)) + "\n")
                    print(f"protected stage-final export step-{step:06d}", flush=True)
            if step % args.resume_every == 0 or done or self.stop_requested or limit:
                save_resume("final" if done else "signal" if self.stop_requested else "periodic")
            if self.stop_requested or limit:
                break
        print(f"finished: step={step} images_seen={images_seen}", flush=True)
        batches._shutdown_workers()
        os._exit(0)

    # ------------------------------------------------------------------------------------- probes
    def prune_exports(self, force_min=False, best_only=False):
        checkpoints = self.args.run / "checkpoints"
        history = [h for h in json.loads((self.args.run / "probes/history.json").read_text())] \
            if (self.args.run / "probes/history.json").exists() else []
        best = max(history, key=lambda h: h["control_score"])["export"] if history and not self.args.no_keep_best else None
        exports = sorted(p for p in checkpoints.glob("step-*") if p.is_dir() and not p.name.endswith(".partial"))
        keep_latest = 0 if best_only else 1 if force_min else self.args.keep_exports
        protected_file = checkpoints / "PROTECTED.txt"
        protected = set(protected_file.read_text().split()) if protected_file.exists() else set()
        keep = ({str(p) for p in exports[-keep_latest:]} if keep_latest else set()) | ({best} if best else set())
        keep |= {str(checkpoints / name) for name in protected}
        for path in exports:
            if str(path) not in keep:
                shutil.rmtree(path)
                print(f"pruned export {path}", flush=True)

    @torch.no_grad()
    def probe(self, step, images_seen, label=None):
        c = self.ctx
        args = self.args
        t0 = time.monotonic()
        name = f"step-{step:06d}"
        out_dir = args.run / "probes" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        export_dir = args.run / "checkpoints" / name
        if free_gb(args.run) < 3.5:
            self.prune_exports(force_min=True)
        info = {"step": step, "images_seen": images_seen, "stage": args.stage, "label": label,
                "init": str(args.init), "manifest": str(args.manifest), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        optimizer = c["optimizer"]
        if not args.export_best_only:
            export(c["control"], export_dir, info,
                   optimizer.master_state() if isinstance(optimizer, MasterOffload) else None)
        control, unet, vae = c["control"], c["unet"], c["vae"]
        had_grads = getattr(self, "flat_grad", None) is not None
        if had_grads:
            self.release_grads()
        control.requires_grad_(False)
        control.eval()
        unet.eval()
        vae.to("cuda")
        torch.cuda.empty_cache()
        probes = P.load_guides(c["lock"])
        baselines = {p["name"]: Image.open(args.run / "probes/baseline" / f"{p['name']}.png").convert("RGB")
                     for p in probes}
        outputs = {}
        for probe in probes:
            image = P.generate(unet, vae, c["scheduler_config"], c["probe_embeds"], probe, control=control)
            image.save(out_dir / f"{probe['name']}.jpg", quality=95)
            outputs[probe["name"]] = image
        scores = P.score(outputs, probes)
        base_scores = json.loads((args.run / "probes/baseline/scores.json").read_text())
        title = (f"{name} images_seen={images_seen} control={scores['control_score']:+.4f} "
                 f"(plain SDXL {base_scores['control_score']:+.4f})  guide | plain SDXL | ControlNet  strength 1.0")
        P.contact_sheet(probes, baselines, outputs, args.run / "probes" / f"{name}.png", title)
        vae.to("cpu")
        control.requires_grad_(True)
        control.train()
        unet.train()
        torch.cuda.empty_cache()
        if had_grads:
            self.allocate_grads()
        result = {"step": step, "images_seen": images_seen, "label": label, "control_score": scores["control_score"],
                  "control_by_group": scores["control_by_group"], "export": str(export_dir),
                  "sheet": str(args.run / "probes" / f"{name}.png"), "seconds": round(time.monotonic() - t0, 1),
                  "peak_gib_during_probe": round(torch.cuda.max_memory_allocated() / GiB, 2)}
        (out_dir / "scores.json").write_text(json.dumps({**result, "cases": scores["cases"]}, indent=2) + "\n")
        history_path = args.run / "probes/history.json"
        history = json.loads(history_path.read_text()) if history_path.exists() else []
        if args.export_best_only:
            previous = max(history, key=lambda h: h["control_score"]) if history else None
            if previous is None or result["control_score"] > previous["control_score"]:
                if previous is not None:  # delete-then-write: the old best is superseded by a higher locked score
                    shutil.rmtree(previous["export"], ignore_errors=True)
                    print(f"replaced best export {previous['export']}", flush=True)
                export(c["control"], export_dir, info,
                       optimizer.master_state() if isinstance(optimizer, MasterOffload) else None)
            else:
                result["export"] = None
        history.append(result)
        history_path.write_text(json.dumps(history, indent=2) + "\n")
        best = max(history, key=lambda h: h["control_score"])
        best_link = args.run / "checkpoints/best"
        if args.no_keep_best or not best["export"] or not Path(best["export"]).exists():
            best = result
        if best["export"]:
            if best_link.is_symlink() or best_link.exists():
                best_link.unlink()
            best_link.symlink_to(Path(best["export"]).name)
        if not args.export_best_only:
            self.prune_exports()
        print(json.dumps({"probe": result}), flush=True)
        return result


if __name__ == "__main__":
    Trainer(parser().parse_args()).run()
