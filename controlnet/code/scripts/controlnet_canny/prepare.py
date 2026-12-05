"""Build captioned Open Images splits and preserve per-photo attribution."""
import argparse
import csv
import hashlib
import io
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image, ImageOps

BUILDING = re.compile(r"\b(buildings?|facades?|skyscrapers?|cathedrals?|clock towers?|campus|courtyards?|apartment blocks?|architecture|houses?|bridges?)\b", re.I)
OUTDOOR = re.compile(r"\b(ponds?|lakes?|rivers?|sky|outdoors?|mountains?|forests?|trees?|gardens?|parks?|landscapes?|streets?|beaches?)\b", re.I)
INDOOR = re.compile(r"\b(inside a room|indoors|living room|kitchen|bedroom|bathroom)\b", re.I)
OPEN_LICENSES = {"creativecommons.org/licenses/by/2.0", "creativecommons.org/licenses/by/4.0"}


def write_manifest(path, rows):
    temporary = path.with_suffix(".partial")
    with temporary.open("w") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def caption_index(path):
    captions = {}
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            caption = " ".join(row["caption"].split())
            if INDOOR.search(caption) or not OUTDOOR.search(caption):
                continue
            caption = re.sub(r"^(?:in (?:this|the) (?:image|picture|photo)[, ]+)?(?:we|i) can see\s+", "", caption, flags=re.I)
            captions[row["image_id"]] = (caption, "architecture" if BUILDING.search(caption) else "outdoor")
    return captions


def collect_metadata(path, captions):
    pools = {"architecture": [], "outdoor": []}
    with path.open() as file:
        for row in csv.DictReader(file):
            image_id = row["ImageID"]
            license_id = row["License"].split("://")[-1].rstrip("/")
            if image_id not in captions or license_id not in OPEN_LICENSES:
                continue
            caption, category = captions[image_id]
            begin = caption.split()
            pools[category].append({
                "id": image_id, "prompt": " ".join(begin[:43]), "category": category,
                "license": row["License"], "source": row["OriginalLandingURL"],
                "original_url": row["OriginalURL"], "creator": row["Author"],
                "title": row["Title"], "dataset": "Open Images V7 with Localized Narratives",
                "image": f"images/{image_id}.jpg",
            })
    return pools


def fetch(row, root, size):
    path = root / row["image"]
    try:
        if not path.exists():
            url = f"https://open-images-dataset.s3.amazonaws.com/train/{row['id']}.jpg"
            with urlopen(url, timeout=15) as response:
                content = response.read(18_000_001)
            if len(content) > 18_000_000:
                return None
            with Image.open(io.BytesIO(content)) as original:
                image = ImageOps.exif_transpose(original)
                if min(image.size) < size:
                    return None
                image = ImageOps.fit(image.convert("RGB"), (size, size), Image.Resampling.LANCZOS)
            temp = path.with_suffix(".part")
            image.save(temp, format="JPEG", quality=95, subsampling=0)
            temp.replace(path)
        return row, hashlib.sha256(path.read_bytes()).digest()
    except (OSError, ValueError, URLError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--train", type=int, default=10000)
    parser.add_argument("--validation", type=int, default=100)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    (args.root / "images").mkdir(exist_ok=True)
    rng = random.Random(190)
    pools = collect_metadata(args.root / "image-metadata.csv", caption_index(args.root / "captions.jsonl"))
    print({category: len(rows) for category, rows in pools.items()}, flush=True)
    train, validation, seen = [], [], set()
    for category, share in (("architecture", 0.7), ("outdoor", 0.3)):
        train_limit = round(args.train * share)
        val_limit = round(args.validation * share)
        rows = pools[category]
        rng.shuffle(rows)
        selected_train, selected_val = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for offset in range(0, len(rows), 96):
                batch = rows[offset:offset + 96]
                for result in pool.map(lambda row: fetch(row, args.root, args.size), batch):
                    if result is None:
                        continue
                    row, digest = result
                    if digest in seen:
                        continue
                    seen.add(digest)
                    creator = row["creator"] or row["id"]
                    key = hashlib.sha256(creator.encode()).digest()
                    val = int.from_bytes(key[:2], "big") % 20 == 0
                    selected, limit = (selected_val, val_limit) if val else (selected_train, train_limit)
                    if len(selected) < limit:
                        selected.append(row)
                if offset % 480 == 0:
                    print(f"{category} train={len(selected_train)}/{train_limit} validation={len(selected_val)}/{val_limit}", flush=True)
                if len(selected_train) == train_limit and len(selected_val) == val_limit:
                    break
        if len(selected_train) != train_limit or len(selected_val) != val_limit:
            raise RuntimeError(f"Too few eligible or reachable {category} images.")
        train += selected_train
        validation += selected_val
        print(f"{category} complete", flush=True)
    rng.shuffle(train)
    rng.shuffle(validation)
    write_manifest(args.root / "train.jsonl", train)
    write_manifest(args.root / "validation.jsonl", validation)
    print(f"Prepared {len(train)} training and {len(validation)} validation photos.", flush=True)


if __name__ == "__main__":
    main()
