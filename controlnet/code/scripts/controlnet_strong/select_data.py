"""Select and download CC BY 2.0 Open Images photos with human Localized Narratives captions.

Stage 1 stores a 512x512 center crop (JPEG q95, 4:2:0). Images whose downloaded size allows it
also get a non-upscaled 1024x768 / 768x1024 center crop for Stage 2. Resumable: every attempt is
appended to downloads.jsonl and skipped on restart. Finalization (dedupe, manifests) is in
finalize_data.py.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/controlnet_canny"))
from prepare_fresh import (  # noqa: E402
    CAPTION_SOURCE, HELDOUT_LANDMARKS, IMAGE_SOURCE, key, photo_account, title_keys,
)

LEGACY = ROOT / "outputs/controlnet-canny/data"
FRESH = ROOT / "outputs/controlnet-canny-fresh/data"
LICENSE = "https://creativecommons.org/licenses/by/2.0/"
S3 = "https://open-images-dataset.s3.amazonaws.com/train/{}.jpg"
HELDOUT_MANIFESTS = [FRESH / f for f in ("validation-native.jsonl", "validation-cached.jsonl", "validation-mid.jsonl")]
HELDOUT_MANIFESTS.append(LEGACY / "validation.jsonl")
DENOISING = ROOT / "outputs/controlnet-canny-fresh/evaluation/denoising-1600.json"

ARCH = re.compile(
    r"\b(buildings?|houses?|skyscrapers?|towers?|church(?:es)?|cathedrals?|temples?|castles?|palaces?|mosques?|"
    r"monuments?|bridges?|fa[cç]ades?|architecture|apartments?|roofs?|huts?|cottages?|domes?|lighthouses?|"
    r"skyline|city|cities|streets?|arches|pillars|balcon(?:y|ies)|sheds?|fort|windmills?|gates?|fences?)\b", re.I)
LAND = re.compile(
    r"\b(trees?|forests?|mountains?|hills?|lakes?|rivers?|sea|ocean|beach(?:es)?|water|ponds?|parks?|gardens?|"
    r"waterfalls?|valley|coast|fields?|grass|rocks?|sand|snow|desert|islands?|plants?|bushes|clouds?)\b", re.I)
PEOPLE = re.compile(
    r"\b(person|persons|people|man|men|woman|women|boy|girl|boys|girls|child|children|kids?|players?|crowd|"
    r"dogs?|cats?|horses?|birds?|animals?|cows?)\b", re.I)
INTERIOR = re.compile(r"\b(inside|interior|indoors?|bedroom|kitchen|bathroom|living room|ceiling|sofa|room)\b", re.I)
NON_PHOTO = re.compile(
    r"\b(illustration|screenshot|collage|rendering|generated image|cartoon|poster|animation|animated|clip ?art|"
    r"logo|graphic|drawing|sketch|painting|text document|edited image|black and white|black & white|"
    r"monochrome|miniature|model building|toy)\b", re.I)


def read_jsonl(path):
    if not path.exists() and path.with_name(path.name + ".gz").exists():
        import gzip
        with gzip.open(path.with_name(path.name + ".gz"), "rt") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def strip_prompt(caption):
    prompt = re.sub(
        r"^(?:(?:in|from) (?:this|the|given) (?:image|picture|photo)[, ]+)?(?:(?:we|i) (?:can |could )?see(?: that)?\s+)",
        "", caption, flags=re.I)
    return " ".join(prompt.split()[:45])


def category(caption):
    if NON_PHOTO.search(caption):
        return None
    indoor = bool(INTERIOR.search(caption))
    if ARCH.search(caption) and not indoor:
        return "architecture"
    if LAND.search(caption) and not indoor:
        return "landscape"
    return "other"


def heldout():
    ids, creators, names, titles = set(), set(), set(), set()
    for path in HELDOUT_MANIFESTS:
        for row in read_jsonl(path):
            ids.add(row["id"])
            if row.get("creator_id"):
                creators.add(row["creator_id"])
            if row.get("creator"):
                names.add(key(row["creator"]))
            titles |= title_keys(row.get("title", ""))
    for case in json.loads(DENOISING.read_text())["cases"]:
        ids.add(case["id"])
        creators.add(case["creator_id"])
    return ids, creators, names, titles


def candidates(args):
    hold_ids, hold_creators, hold_names, hold_titles = heldout()
    existing = set()
    for name in ("train.jsonl", "train-high-curated.jsonl", "train-native.jsonl", "train-mid.jsonl", "train-stage1.jsonl"):
        existing |= {row["id"] for row in read_jsonl(FRESH / name)}
    existing |= {row["id"] for row in read_jsonl(LEGACY / "train.jsonl")}
    captions = {}
    with (LEGACY / "captions.jsonl").open() as stream:
        for line in stream:
            raw = json.loads(line)
            if raw.get("dataset_id", "open_images") == "open_images":
                captions.setdefault(raw["image_id"], raw)
    counts, pools = Counter(), {"architecture": [], "landscape": [], "other": []}
    with (LEGACY / "image-metadata.csv").open() as stream:
        for photo in csv.DictReader(stream):
            image_id = photo["ImageID"]
            raw = captions.get(image_id)
            if raw is None or photo["Subset"] != "train":
                continue
            counts["captioned_train"] += 1
            if photo["License"] != LICENSE:
                counts["not_cc_by_2.0"] += 1
                continue
            if not all(photo[n].strip() for n in ("OriginalLandingURL", "OriginalURL", "Author", "AuthorProfileURL")):
                counts["missing_attribution"] += 1
                continue
            creator_id = photo_account(photo)
            if not creator_id:
                counts["no_flickr_profile"] += 1
                continue
            if image_id in hold_ids:
                counts["heldout_id"] += 1
                continue
            if creator_id in hold_creators or key(photo["Author"]) in hold_names:
                counts["heldout_creator"] += 1
                continue
            if title_keys(photo["Title"]) & hold_titles or HELDOUT_LANDMARKS.search(photo["Title"] + " " + raw["caption"]):
                counts["heldout_title_or_landmark"] += 1
                continue
            if image_id in existing:
                counts["already_in_team_manifests"] += 1
                continue
            caption = " ".join(raw["caption"].split())
            group = category(caption)
            if group is None:
                counts["non_photo_caption"] += 1
                continue
            pools[group].append({
                "id": image_id, "prompt": strip_prompt(caption), "caption": raw["caption"],
                "caption_annotator": raw["annotator_id"], "caption_license": "https://creativecommons.org/licenses/by/4.0/",
                "caption_source": CAPTION_SOURCE, "dataset": "Open Images V7", "dataset_source": IMAGE_SOURCE,
                "license": photo["License"], "source": photo["OriginalLandingURL"], "original_url": photo["OriginalURL"],
                "original_md5_b64": photo["OriginalMD5"], "creator": photo["Author"],
                "creator_profile": photo["AuthorProfileURL"], "creator_id": creator_id, "title": photo["Title"],
                "category": group, "people_or_animals_in_caption": bool(PEOPLE.search(caption)),
                "download_url": S3.format(image_id),
            })
    counts.update({f"pool_{name}": len(rows) for name, rows in pools.items()})
    return pools, counts


def ordered(pools, quotas, per_creator, seed):
    """Interleave categories by quota share; within each, people/animal-free captions first, creator-capped."""
    rng = random.Random(seed)
    queues = {}
    for name, rows in pools.items():
        rng.shuffle(rows)
        rows.sort(key=lambda r: r["people_or_animals_in_caption"] if name != "other" else 0)
        taken, queue = Counter(), []
        for row in rows:
            if taken[row["creator_id"]] < per_creator:
                taken[row["creator_id"]] += 1
                queue.append(row)
        queues[name] = queue
    total = sum(quotas.values())
    out, cursor = [], dict.fromkeys(queues, 0)
    while any(cursor[n] < len(queues[n]) for n in queues):
        for name in queues:
            burst = max(1, round(20 * quotas[name] / total))
            out.extend(queues[name][cursor[name]:cursor[name] + burst])
            cursor[name] += burst
    return out


def grayscale(image):
    small = np.asarray(image.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.int16)
    return float((small.max(axis=2) - small.min(axis=2)).mean()) < 6.0


def stage2_crop(image):
    width, height = image.size
    target = (1024, 768) if width >= height else (768, 1024)
    scale = max(target[0] / width, target[1] / height)
    if scale > 1.0:
        return None, None
    resized = (max(target[0], round(width * scale)), max(target[1], round(height * scale)))
    if resized != image.size:
        image = image.resize(resized, Image.Resampling.LANCZOS)
    left, top = (resized[0] - target[0]) // 2, (resized[1] - target[1]) // 2
    return image.crop((left, top, left + target[0], top + target[1])), (resized, top, left)


class Downloader:
    def __init__(self, args, quotas):
        self.args, self.quotas = args, quotas
        self.lock = threading.Lock()
        self.log = args.root / "downloads.jsonl"
        self.failures = args.root / "download-failures.tsv"
        self.done, self.kept, self.stage2, self.bytes = set(), Counter(), 0, Counter()
        if self.log.exists():
            for row in read_jsonl(self.log):
                self.done.add(row["id"])
                if row["status"] == "ok":
                    self.kept[row["category"]] += 1
                    self.bytes["512"] += row["bytes_512"]
                    if row.get("image_1024"):
                        self.stage2 += 1
                        self.bytes["1024"] += row["bytes_1024"]

    def full(self, group):
        return self.kept[group] >= self.quotas[group] or self.bytes["512"] >= self.args.max_bytes_512

    def write(self, record):
        with self.lock:
            with self.log.open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            if record["status"] == "ok":
                self.kept[record["category"]] += 1
                self.bytes["512"] += record["bytes_512"]
                if record.get("image_1024"):
                    self.stage2 += 1
                    self.bytes["1024"] += record["bytes_1024"]

    def fail(self, row, error):
        with self.lock, self.failures.open("a") as stream:
            stream.write(f"{row['id']}\t{row['download_url']}\t{error}\n")

    def fetch(self, row):
        if row["id"] in self.done or self.full(row["category"]):
            return
        blob, error = None, ""
        for attempt in range(4):
            try:
                request = Request(row["download_url"], headers={"User-Agent": "python-urllib"})
                with urlopen(request, timeout=20) as stream:
                    blob = stream.read(30_000_001)
                break
            except HTTPError as exc:
                error = f"HTTP {exc.code}"
                if exc.code in (403, 404):
                    break
            except (OSError, ValueError) as exc:
                error = type(exc).__name__ + ": " + str(exc)[:80]
            time.sleep(1.5 * 3 ** attempt)
        if blob is None:
            self.fail(row, error)
            self.write({"id": row["id"], "status": "download_failed", "category": row["category"], "error": error})
            return
        try:
            with Image.open(io.BytesIO(blob)) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
        except (OSError, ValueError) as exc:
            self.fail(row, "decode: " + str(exc)[:80])
            self.write({"id": row["id"], "status": "decode_failed", "category": row["category"]})
            return
        width, height = image.size
        base = {"id": row["id"], "category": row["category"], "download_width": width, "download_height": height,
                "download_sha256": hashlib.sha256(blob).hexdigest(), "download_bytes": len(blob)}
        if min(width, height) < 512:
            self.write({**base, "status": "short_side_lt_512"})
            return
        if grayscale(image):
            self.write({**base, "status": "grayscale"})
            return
        scale = 512 / min(width, height)
        resized = (max(512, round(width * scale)), max(512, round(height * scale)))
        small = image.resize(resized, Image.Resampling.LANCZOS)
        left, top = (resized[0] - 512) // 2, (resized[1] - 512) // 2
        path = self.args.root / "images512" / f"{row['id']}.jpg"
        buffer = io.BytesIO()
        small.crop((left, top, left + 512, top + 512)).save(buffer, format="JPEG", quality=95, subsampling=2)
        path.write_bytes(buffer.getvalue())
        record = {**base, "status": "ok", "image": str(path.relative_to(self.args.root)), "bytes_512": buffer.tell(),
                  "crop_512": {"resized": list(resized), "top": top, "left": left}}
        if self.stage2 < self.args.stage2:
            crop, info = stage2_crop(image)
            if crop is not None:
                path2 = self.args.root / "images1024" / f"{row['id']}.jpg"
                buffer2 = io.BytesIO()
                crop.save(buffer2, format="JPEG", quality=95, subsampling=2)
                path2.write_bytes(buffer2.getvalue())
                record.update({"image_1024": str(path2.relative_to(self.args.root)), "bytes_1024": buffer2.tell(),
                               "crop_1024": {"size": list(crop.size), "resized": list(info[0]), "top": info[1],
                                             "left": info[2]}})
        self.write(record)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "outputs/controlnet-strong/data")
    cli.add_argument("--architecture", type=int, default=16000)
    cli.add_argument("--landscape", type=int, default=9000)
    cli.add_argument("--other", type=int, default=5700)
    cli.add_argument("--stage2", type=int, default=3600)
    cli.add_argument("--per-creator", type=int, default=40)
    cli.add_argument("--max-bytes-512", type=float, default=3.9e9)
    cli.add_argument("--workers", type=int, default=24)
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args()
    for sub in ("images512", "images1024"):
        (args.root / sub).mkdir(parents=True, exist_ok=True)
    quotas = {"architecture": args.architecture, "landscape": args.landscape, "other": args.other}
    pools, counts = candidates(args)
    queue = ordered(pools, quotas, args.per_creator, 261127)
    counts["queue"] = len(queue)
    print(json.dumps(dict(counts)), flush=True)
    candidates_path = args.root / "candidates.jsonl"
    if not candidates_path.exists():
        with candidates_path.open("w") as stream:
            for row in queue:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        queue = read_jsonl(candidates_path)
    (args.root / "selection-audit.json").write_text(json.dumps(
        {"counts": dict(counts), "quotas": quotas, "per_creator_cap": args.per_creator,
         "license": LICENSE, "heldout_manifests": [str(p) for p in HELDOUT_MANIFESTS] + [str(DENOISING)]}, indent=2) + "\n")
    if args.dry_run:
        return
    downloader = Downloader(args, quotas)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(queue), 480):
            if all(downloader.full(n) for n in quotas):
                break
            list(pool.map(downloader.fetch, queue[start:start + 480]))
            elapsed = time.monotonic() - started
            print(f"[{time.strftime('%H:%M:%S')}] scanned={start + 480} kept={dict(downloader.kept)} "
                  f"stage2={downloader.stage2} bytes512={downloader.bytes['512'] / 1e9:.2f}GB "
                  f"bytes1024={downloader.bytes['1024'] / 1e9:.2f}GB elapsed={elapsed / 60:.1f}min", flush=True)
    print("download complete", json.dumps({"kept": dict(downloader.kept), "stage2": downloader.stage2}), flush=True)


if __name__ == "__main__":
    main()
