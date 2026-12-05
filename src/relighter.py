"""Living Light - Gate 5: a lightweight learned continuous relighter.

This is NOT a diffusion model and is not presented as one. It is a small
conditional CNN (a "neural residual relighter", the exploratory baseline the
brief allows) trained to predict the *difference* between the physical render
and the SDXL/ControlNet-refined render, given the physical lighting state.

    refined ~= physical + f_theta(conditions)

Conditions, all produced by the physical pipeline, never by a network:
    physical render (3)      the tone-mapped ray-traced frame
    direct beam map (3)      the colour the window is actually throwing
    lit mask (1)             where direct light lands
    surface normals (3)      time-invariant
    depth (1)                time-invariant
    light direction (3)      broadcast
    is-moon flag (1)         broadcast
    log incident illuminance (1), cinematic EV (1)   broadcast
    light colour (3)         broadcast
    time embedding (4)       sin/cos of 2*pi*t/24 and of 4*pi*t/24

Why it is interesting: SDXL img2img costs ~1.5 s per frame and can only be run
at times someone chose in advance. If a 1-2 M parameter CNN can reproduce its
output at *intermediate* times it never saw, then the diffusion refinement can
be made continuous and real-time. The train/test split is built precisely to
test that: training uses whole hours, testing uses the half hours in between.

Fails loudly rather than quietly: if the learned model does not beat simply
using the physical render, the evaluation says so and the demo keeps the
physical pipeline.
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import render as R
import sunsky_v1 as sunsky
from scene import Scene
from scene_guide import SceneGuide

DEV = "cuda" if torch.cuda.is_available() else "cpu"
COND_CH = 3 + 3 + 1 + 3 + 1 + 3 + 1 + 2 + 3 + 4      # = 24


# --------------------------------------------------------------------------- #
def conditions(t, phys, beam, lit, normals, depth, st, ev, device=DEV):
    """Stack every conditioning buffer into one (C, H, W) tensor in [-1, 1]-ish."""
    H, W = phys.shape[:2]
    f = lambda a: torch.tensor(a.astype(np.float32) / 255.0, device=device)
    ch = [f(cv2.cvtColor(phys, cv2.COLOR_BGR2RGB)).permute(2, 0, 1),
          f(cv2.cvtColor(beam, cv2.COLOR_BGR2RGB)).permute(2, 0, 1),
          f(lit)[None],
          f(normals).permute(2, 0, 1),
          f(depth)[None]]
    sun_e = float(st["sun_E"]) * float(st["sun_cos_window"])
    moon_e = float(st["moon_E"]) * float(st["moon_cos_window"])
    is_moon = 1.0 if moon_e > sun_e else 0.0
    key = "moon" if is_moon else "sun"
    d = np.asarray(st[f"{key}_dir"], np.float32)
    col = np.asarray(st[f"{key}_rgb"], np.float32)
    inc = max(sun_e + moon_e + 0.5 * float(st["sky_E"]), 1e-9)
    scal = [*d, is_moon, (math.log10(inc) + 9.0) / 9.0, ev / 16.0, *col,
            math.sin(2 * math.pi * t / 24), math.cos(2 * math.pi * t / 24),
            math.sin(4 * math.pi * t / 24), math.cos(4 * math.pi * t / 24)]
    sc_t = torch.tensor(scal, dtype=torch.float32, device=device)
    ch.append(sc_t[:, None, None].expand(len(scal), H, W))
    return torch.cat(ch, 0)


class Relighter(nn.Module):
    """Small residual U-Net. Fully convolutional, so it runs at any resolution."""

    def __init__(self, cin=COND_CH, base=32):
        super().__init__()
        blk = lambda a, b: nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
            nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())
        self.e1 = blk(cin, base)
        self.e2 = blk(base, base * 2)
        self.e3 = blk(base * 2, base * 4)
        self.mid = blk(base * 4, base * 4)
        self.d3 = blk(base * 8, base * 2)
        self.d2 = blk(base * 4, base)
        self.d1 = blk(base * 2, base)
        self.out = nn.Conv2d(base, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)       # start as the identity

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        m = self.mid(F.avg_pool2d(e3, 2))
        u = F.interpolate(m, size=e3.shape[-2:], mode="nearest")
        d3 = self.d3(torch.cat([u, e3], 1))
        u = F.interpolate(d3, size=e2.shape[-2:], mode="nearest")
        d2 = self.d2(torch.cat([u, e2], 1))
        u = F.interpolate(d2, size=e1.shape[-2:], mode="nearest")
        d1 = self.d1(torch.cat([u, e1], 1))
        return torch.tanh(self.out(d1)) * 0.5     # residual, +-0.5 in [0,1] units


# --------------------------------------------------------------------------- #
def build_dataset(design, tag, mode="cinematic", width=1152):
    sc = Scene()
    sc.camera.width = width
    sc.camera.height = int(round(width * 9 / 16 / 8) * 8)
    glass = R.Glass(design)
    sg = SceneGuide(glass, sc, design)
    S = sg.static()
    base = os.path.join(ROOT, "outputs", "refined", design, tag)
    items = []
    for fn in sorted(os.listdir(base)):
        if not fn.endswith("_refined.png"):
            continue
        t = float(fn[1:6].replace("p", "."))
        phys = cv2.imread(os.path.join(base, fn.replace("_refined", "_physical")))
        ref = cv2.imread(os.path.join(base, fn))
        d = sg.dynamic(t, mode)
        c = conditions(t, phys, d["beam"], d["lit"], S["normals"], S["depth"],
                       d["state"], d["ev"])
        y = torch.tensor(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0,
                         device=DEV).permute(2, 0, 1)
        x0 = torch.tensor(cv2.cvtColor(phys, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0,
                          device=DEV).permute(2, 0, 1)
        items.append({"t": t, "cond": c, "y": y, "phys": x0})
    items.sort(key=lambda a: a["t"])
    return items, sc, glass, sg, S


def split(items):
    """Train on the whole hours, test on the half hours strictly between them."""
    tr = [i for i in items if abs(i["t"] - round(i["t"])) < 1e-6]
    te = [i for i in items if abs(i["t"] - round(i["t"])) >= 1e-6]
    return tr, te


def grad_loss(a, b):
    gx = lambda z: z[..., :, 1:] - z[..., :, :-1]
    gy = lambda z: z[..., 1:, :] - z[..., :-1, :]
    return (gx(a) - gx(b)).abs().mean() + (gy(a) - gy(b)).abs().mean()


def train(items, steps=3000, crop=256, batch=8, lr=2e-4, seed=0, log=None):
    torch.manual_seed(seed)
    net = Relighter().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = np.random.RandomState(seed)
    H, W = items[0]["y"].shape[-2:]
    hist = []
    t0 = time.time()
    for s in range(steps):
        xs, ys, ps = [], [], []
        for _ in range(batch):
            it = items[rng.randint(len(items))]
            y0 = rng.randint(0, H - crop + 1)
            x0 = rng.randint(0, W - crop + 1)
            xs.append(it["cond"][:, y0:y0 + crop, x0:x0 + crop])
            ys.append(it["y"][:, y0:y0 + crop, x0:x0 + crop])
            ps.append(it["phys"][:, y0:y0 + crop, x0:x0 + crop])
        x = torch.stack(xs)
        y = torch.stack(ys)
        p = torch.stack(ps)
        pred = (p + net(x)).clamp(0, 1)
        loss = F.l1_loss(pred, y) + 0.5 * grad_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if s % 200 == 0 or s == steps - 1:
            base = F.l1_loss(p, y).item()
            hist.append({"step": s, "loss": loss.item(),
                         "l1_model": F.l1_loss(pred, y).item(), "l1_physical": base})
            print(f"  step {s:5d}  loss {loss.item():.5f}  "
                  f"L1 model {F.l1_loss(pred,y).item():.5f} vs physical {base:.5f}  "
                  f"({time.time()-t0:.0f}s)")
    return net, hist


@torch.no_grad()
def evaluate(net, items, label):
    net.eval()
    rows = []
    for it in items:
        pred = (it["phys"] + net(it["cond"][None])[0]).clamp(0, 1)
        l1_m = F.l1_loss(pred, it["y"]).item()
        l1_p = F.l1_loss(it["phys"], it["y"]).item()
        mse_m = F.mse_loss(pred, it["y"]).item()
        mse_p = F.mse_loss(it["phys"], it["y"]).item()
        rows.append({"t": it["t"], "l1_model": l1_m, "l1_physical": l1_p,
                     "psnr_model": 10 * math.log10(1.0 / max(mse_m, 1e-12)),
                     "psnr_physical": 10 * math.log10(1.0 / max(mse_p, 1e-12))})
    lm = float(np.mean([r["l1_model"] for r in rows]))
    lp = float(np.mean([r["l1_physical"] for r in rows]))
    pm = float(np.mean([r["psnr_model"] for r in rows]))
    pp = float(np.mean([r["psnr_physical"] for r in rows]))
    print(f"{label:>22}: L1 {lm:.5f} vs physical {lp:.5f} "
          f"({(1-lm/lp)*100:+.1f}%)   PSNR {pm:.2f} vs {pp:.2f} dB "
          f"({pm-pp:+.2f} dB)")
    net.train()
    return {"label": label, "n": len(rows), "l1_model": lm, "l1_physical": lp,
            "l1_improvement_pct": (1 - lm / lp) * 100,
            "psnr_model_db": pm, "psnr_physical_db": pp,
            "psnr_gain_db": pm - pp, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="rose_celestial")
    ap.add_argument("--tag", default="dataset")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bake-step-min", type=int, default=20)
    ap.add_argument("--bake-width", type=int, default=768)
    ap.add_argument("--no-bake", action="store_true")
    args = ap.parse_args()

    print("building dataset ...")
    items, sc, glass, sg, S = build_dataset(args.design, args.tag)
    tr, te = split(items)
    print(f"  {len(items)} frames  ->  {len(tr)} train (whole hours), "
          f"{len(te)} test (half hours, never seen)")
    net, hist = train(tr, steps=args.steps)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"\nmodel: {n_par/1e6:.2f} M parameters")
    res = {"design": args.design, "params": n_par, "steps": args.steps,
           "train_times": [i["t"] for i in tr], "test_times": [i["t"] for i in te],
           "history": hist,
           "train": evaluate(net, tr, "train (seen times)"),
           "test": evaluate(net, te, "test (UNSEEN times)")}

    ck = os.path.join(ROOT, "outputs", "relighter")
    os.makedirs(ck, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "cond_ch": COND_CH},
               os.path.join(ck, f"relighter_{args.design}.pt"))

    # latency
    with torch.no_grad():
        x = items[0]["cond"][None]
        for _ in range(3):
            net(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            net(x)
        torch.cuda.synchronize()
        res["inference_ms_full_res"] = (time.time() - t0) / 10 * 1000
        res["resolution"] = list(items[0]["y"].shape[-2:])
    res["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
    print(f"inference {res['inference_ms_full_res']:.1f} ms at "
          f"{res['resolution']}  (SDXL img2img was ~1500 ms)")

    rp = os.path.join(ROOT, "ideation", "reports_v1", f"gate5_relighter_{args.design}.json")
    with open(rp, "w") as f:
        json.dump(res, f, indent=1)
    print(f"-> {rp}")

    # qualitative strip at unseen times
    strip = []
    with torch.no_grad():
        for it in te[::max(1, len(te) // 4)][:4]:
            pr = (it["phys"] + net(it["cond"][None])[0]).clamp(0, 1)
            trio = [it["phys"], pr, it["y"]]
            trio = [cv2.cvtColor((a.permute(1, 2, 0).cpu().numpy() * 255)
                                 .astype(np.uint8), cv2.COLOR_RGB2BGR) for a in trio]
            trio = [cv2.resize(a, (360, 200)) for a in trio]
            for a, lb in zip(trio, (f"t={it['t']:.1f} physical", "learned", "SDXL target")):
                cv2.putText(a, lb, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(a, lb, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (255, 255, 255), 1, cv2.LINE_AA)
            strip.append(np.hstack(trio))
    cv2.imwrite(os.path.join(ROOT, "ideation", "reports_v1", "gate5_unseen_times.png"),
                np.vstack(strip))
    print("-> ideation/reports_v1/gate5_unseen_times.png")


if __name__ == "__main__":
    main()
