"""Figures for the Living Light (KAIST) poster and write-up.

All data come from the team repository github.com/ab-rin/living-light
(commit in assets/REPO_COMMIT.txt):
  * fig_sunmoon.png  - sun/moon altitude and illuminance on the window plane over
                       Feb 1 2026 at KAIST, computed with the repository's own src/sunsky.py
  * fig_refine.png   - the repository's Gate-4 measurement (ideation/reports_v1/gate4_strength_sweep.json):
                       how much of the projected glass pattern survives SDXL img2img refinement
  * fig_four.jpg     - four 1920-px renders of the latest version (assets/church/, rendered from the repo
                       with src/v2/render2.py --design church_s3 --times 8.5 12.5 18.5 0.5 --width 1920)
  * fig_window.jpg   - the repo's writeup/figures/fig_window_pipeline.jpg (copied unchanged)
  * fig_paint.jpg    - the repo's writeup/figures/fig_chapel_paintings.jpg (copied unchanged)
  * fig_cn.jpg       - team ControlNet example: code-drawn line drawing -> SDXL + ControlNet output
  * closeup.jpg      - crop of the 12:30 render around the window (poster)

  python make_figures.py --repo /path/to/living-light
"""
import argparse, json, os, shutil, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
A, F = os.path.join(HERE, "assets"), os.path.join(ROOT, "writeup", "figures")
K = os.path.join(ROOT, "reports", "kaist")                 # committed renders of the result
D = A                                                     # fig_window_pipeline.jpg, fig_chapel_paintings.jpg
SUN, MOON = "#C77F12", "#2F5D9E"          # validated pair (dataviz validator: all checks pass)
INK, MUTE, GRID = "#1A1A1A", "#5A5A5A", "#E3E3E3"
LIB = "/usr/share/fonts/truetype/liberation"
for f in ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"):
    font_manager.fontManager.addfont(os.path.join(LIB, f))
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "axes.edgecolor": MUTE,
                     "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False})
RENDERS = [(0.5, "00:30"), (8.5, "08:30"), (12.5, "12:30"), (18.5, "18:30")]


def sunmoon(repo):
    sys.path.insert(0, os.path.join(repo, "src"))
    import sunsky
    t = np.arange(0.0, 24.001, 0.05)                     # Feb 1 2026, 00:00 -> 24:00 KST (the renderer's date)
    st = [sunsky.state(float(x), sunsky.SITE) for x in t]
    sa = np.array([float(s["sun_alt"]) for s in st]); ma = np.array([float(s["moon_alt"]) for s in st])
    se = np.array([float(s["sun_E"] * s["sun_cos_window"]) for s in st]) * sunsky.LUX_REF
    me = np.array([float(s["moon_E"] * s["moon_cos_window"]) for s in st]) * sunsky.LUX_REF
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.05], hspace=0.12))
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for h, lab in RENDERS:
            ax.axvline(h, color="#BDBDBD", lw=1.0, ls=(0, (2, 2)), zorder=0)
    a1.plot(t, sa, color=SUN, lw=2, label="Sun"); a1.plot(t, ma, color=MOON, lw=2, label="Full moon")
    a1.axhline(0, color=MUTE, lw=0.8)
    a1.set_ylabel("altitude (deg)"); a1.set_ylim(-70, 85)
    a1.text(12.2, 41, "Sun", color=INK, fontsize=11, fontweight="bold")
    a1.text(0.5, 30, "Full moon", color=INK, fontsize=11, fontweight="bold")
    for h, lab in RENDERS:
        a1.text(h, 80, lab, ha="center", va="bottom", fontsize=9, color=MUTE)
    a1.legend(loc="lower center", frameon=False, fontsize=9, ncol=2)
    se_p = np.where(se > 1.0, se, np.nan); me_p = np.where(me > 1e-3, me, np.nan)   # gaps, not floor lines
    a2.semilogy(t, se_p, color=SUN, lw=2, label="Sun"); a2.semilogy(t, me_p, color=MOON, lw=2, label="Full moon")
    a2.set_ylim(1e-3, 3e5); a2.set_ylabel("lux on the window\n(direct, normal to glass)")
    i_s, i_m = int(np.argmax(se)), int(np.argmax(me))
    a2.annotate(f"{se[i_s]:,.0f} lx", (t[i_s], se[i_s]), xytext=(t[i_s] + 0.4, se[i_s] * 2.6), fontsize=9, color=INK, va="center")
    a2.annotate(f"{me[i_m]:.2f} lx", (t[i_m], me[i_m]), xytext=(t[i_m] + 0.9, me[i_m] * 3.5), fontsize=9, color=INK, va="center")
    a2.set_xlim(0, 24); a2.set_xticks(range(0, 25, 3)); a2.set_xticklabels([f"{h % 24:02d}:00" for h in range(0, 25, 3)])
    a2.set_xlabel("KAIST, 1 February 2026 (KST)")
    fig.savefig(os.path.join(F, "fig_sunmoon.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return dict(sun_max_lux=float(se.max()), moon_max_lux=float(me.max()), sun_noon_alt=float(sa.max()), moon_max_alt=float(ma.max()))


def refine():
    d = json.load(open(os.path.join(A, "gate4_strength_sweep.json")))
    s = [r["strength"] for r in d["rows"]]; k = [100 * r["rank_retained"] for r in d["rows"]]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    x = np.arange(len(s))
    ax.bar(x, k, width=0.62, color=MOON)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:.2f}" for v in s])
    ax.set_ylim(0, 100); ax.set_ylabel("projected pattern\nretained (%)"); ax.set_xlabel("SDXL img2img strength (+ ControlNet)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for i in (1, len(s) - 1):
        ax.text(x[i], k[i] + 2.5, f"{k[i]:.0f}%", ha="center", fontsize=10, color=INK)
    fig.savefig(os.path.join(F, "fig_refine.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return dict(zip([f"{v:.2f}" for v in s], [round(v, 1) for v in k]))


def font(sz, bold=False):
    return ImageFont.truetype(os.path.join(LIB, "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"), sz)




def four():
    names = [("feb01_0830_morning.jpg", "08:30  morning"), ("feb01_1230_midday.jpg", "12:30  midday"),
             ("feb01_1830_evening.jpg", "18:30  evening prayer"), ("feb01_0030_fullmoon.jpg", "00:30  full-moon night")]
    W, H, g = 1920, 1080, 16
    can = Image.new("RGB", (2 * W + g, 2 * H + g), "white")
    for i, (f, lab) in enumerate(names):
        im = Image.open(os.path.join(K, f)).convert("RGB")
        d = ImageDraw.Draw(im); fn = font(56, True)
        bb = d.textbbox((0, 0), lab, font=fn)
        d.rectangle([24, 24, 24 + bb[2] + 36, 24 + bb[3] + 28], fill=(0, 0, 0))
        d.text((42, 34), lab, font=fn, fill=(255, 255, 255))
        can.paste(im, ((i % 2) * (W + g), (i // 2) * (H + g)))
    can.thumbnail((2600, 2600), Image.LANCZOS)
    can.save(os.path.join(F, "fig_four.jpg"), quality=88)


def copies():
    Image.open(os.path.join(D, "fig_window_pipeline.jpg")).save(os.path.join(F, "fig_window.jpg"), quality=92)
    Image.open(os.path.join(D, "fig_chapel_paintings.jpg")).save(os.path.join(F, "fig_paint.jpg"), quality=92)


def cn_example():
    a = Image.open(os.path.join(A, "house-sketch-input.png")).convert("RGB")
    b = Image.open(os.path.join(A, "house-sketch-anime-seed190.png")).convert("RGB")
    T, g = 90, 40
    can = Image.new("RGB", (a.width + b.width + g, a.height + T), "white")
    can.paste(a, (0, T)); can.paste(b, (a.width + g, T))
    d = ImageDraw.Draw(can); fn = font(40, True)
    d.rectangle([0, T, a.width - 1, T + a.height - 1], outline=(150, 150, 150), width=2)
    d.text((6, 18), "line drawing (code-drawn)", font=fn, fill=INK)
    d.text((a.width + g + 6, 18), "SDXL + team ControlNet", font=fn, fill=INK)
    can.save(os.path.join(F, "fig_cn.jpg"), quality=90)


def closeup():
    Image.open(os.path.join(K, "frame_closeup.jpg")).convert("RGB").save(os.path.join(F, "closeup.jpg"), quality=90)
    abl = os.path.join(K, "fig_controlnet_ablation.jpg")
    if os.path.exists(abl):
        shutil.copy(abl, os.path.join(F, "fig_ablation.jpg"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); a = ap.parse_args()
    os.makedirs(F, exist_ok=True)
    info = dict(sunmoon=sunmoon(a.repo), refine=refine())
    four(); copies(); cn_example(); closeup()
    json.dump(info, open(os.path.join(F, "figure_numbers.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
