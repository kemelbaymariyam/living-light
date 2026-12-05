"""Save contact sheets of 32 random (image, condition) pairs per condition type."""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from conditions import make_condition


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path, help="Output prefix; writes <prefix>-<type>.png")
    cli.add_argument("--count", type=int, default=32)
    cli.add_argument("--seed", type=int, default=7)
    args = cli.parse_args()
    root = args.manifest.parent
    rows = [json.loads(line) for line in args.manifest.open()]
    rng = random.Random(args.seed)
    for kind in ("canny", "xdog", "sketch"):
        picks = rng.sample(rows, args.count)
        tile = 256
        sheet = Image.new("RGB", (tile * 8, tile * ((args.count + 3) // 4)), "gray")
        log = []
        for i, row in enumerate(picks):
            path = root / row["image"]
            rgb = np.asarray(Image.open(path).convert("RGB"))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            seed = 1000 * args.seed + i
            cond, info = make_condition(gray, seed, kind)
            log.append({"id": row["id"], "seed": seed, **info, "line_fraction": round(float((cond > 0).mean()), 4)})
            x, y = (i % 4) * 2 * tile, (i // 4) * tile
            sheet.paste(Image.fromarray(rgb).resize((tile, tile)), (x, y))
            sheet.paste(Image.fromarray(cond).convert("RGB").resize((tile, tile), Image.Resampling.BOX), (x + tile, y))
            ImageDraw.Draw(sheet).text((x + tile + 3, y + 3), f"{i}", fill=(255, 64, 64))
        out = args.output.with_name(args.output.name + f"-{kind}.png")
        sheet.save(out)
        out.with_suffix(".json").write_text(json.dumps(log, indent=1) + "\n")
        print(out, "mean line fraction", round(float(np.mean([e["line_fraction"] for e in log])), 4))


if __name__ == "__main__":
    main()
