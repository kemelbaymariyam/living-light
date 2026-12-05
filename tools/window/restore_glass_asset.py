"""Restore the final window's glass asset in outputs/ from the committed copies, so the renderer runs on a fresh clone.

The window used for every result is committed at full size as viewer2/glass_church_s3.png (rgb = transmittance,
alpha = glass vs lead) and viewer2/surf_church_s3.png (wavy-glass normals, scatter, aperture). The renderer reads
them from outputs/v2/glass/church_s3/ (outputs/ is not committed); this script copies them there and writes the
palette.json metadata. chosen.json is written only if it does not exist yet (or with --force).

    python tools/window/restore_glass_asset.py
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="church_s3")
    ap.add_argument("--force", action="store_true", help="also overwrite outputs/v2/glass/chosen.json")
    a = ap.parse_args()
    out = ROOT / "outputs/v2/glass" / a.design
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / f"viewer2/glass_{a.design}.png", out / "glass_rgba.png")
    shutil.copy(ROOT / f"viewer2/surf_{a.design}.png", out / "glass_surface.png")
    for f in ("glass_rgba", "glass_surface"):                 # export2.py reads the *_web copies
        shutil.copy(out / f"{f}.png", out / f"{f}_web.png")
    rgba = np.asarray(Image.open(out / "glass_rgba.png"))
    ap_ = np.asarray(Image.open(out / "glass_surface.png"))[..., 3] > 127
    lin = lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)  # noqa: E731
    tau = lin(rgba[..., :3] / 255.0)
    meta = {"design": a.design, "candidate": "church-s3-x4", "source": "restored from committed viewer2/ copies",
            "crop_box_px": [248, 522, 2548, 5632], "texture": [rgba.shape[1], rgba.shape[0]],
            "aspect_w_over_h": rgba.shape[1] / rgba.shape[0], "aperture": "round arch, radius = width / 2",
            "mean_tau_rgb": [round(float(v), 5) for v in tau[ap_].mean(0)],
            "glass_fraction_of_aperture": float((rgba[..., 3][ap_] / 255).mean()), "lead_source": "paint"}
    (out / "palette.json").write_text(json.dumps(meta, indent=1))
    chosen = out.parent / "chosen.json"
    if a.force or not chosen.exists():
        chosen.write_text(json.dumps({"primary": a.design, "designs": [{"design": a.design,
                                                                        "candidate": "church-s3-x4"}]}, indent=1))
    print(out)


if __name__ == "__main__":
    main()
