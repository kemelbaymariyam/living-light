"""Audit Open Images/Localized Narratives and recover a native-resolution training subset."""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageOps

from prepare import BUILDING, OPEN_LICENSES, OUTDOOR, write_manifest

FACADES = re.compile(r"\b(fa[çc]ades?|windows?|storeys?|stories|balcon(?:y|ies)|glass walls?|arches)\b", re.I)
ANGLES = re.compile(r"\b(corner|perspective|looking up|side of the building|aerial|across the street|view from)\b", re.I)
EXCLUDE = re.compile(r"\b(inside|interior|bedroom|kitchen|bathroom|living room|ceiling|sofa|painting|illustration|screenshot|collage|rendering|generated image|miniature|model building)\b", re.I)
OUTDOOR_DETAIL = re.compile(r"\b(lakes?|ponds?|rivers?|mountains?|forest|hills?|beaches?|waterfront|streets?|gardens?)\b", re.I)
TITLE_WORDS = re.compile(r"[^\w]+")
HELDOUT_LANDMARKS = re.compile(
    r"\b(plearnwan|trump tower|tokyo tower|kissing tower|high holborn|kasuga taisha|"
    r"north michigan ave|north ave.{0,5}bridge|thermopolis|botolan|ulleung|garbatella)\b|春日大社", re.I,
)
CAPTION_SOURCE = "https://google.github.io/localized-narratives/"
IMAGE_SOURCE = "https://storage.googleapis.com/openimages/web/download_v7.html"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def key(text):
    return TITLE_WORDS.sub(" ", text.casefold()).strip()


def title_group(title):
    return re.sub(r"\b(?:img|dsc|dscf|pict|photo|picture|frame|scan|\d+)\b", " ", key(title)).split()


def title_keys(title):
    words = title_group(title)
    if len(words) < 2:
        return set()
    return {" ".join(words)}


def photo_account(row):
    parsed = urlparse(row["AuthorProfileURL"])
    if parsed.hostname not in {"www.flickr.com", "flickr.com"}:
        return ""
    parts = parsed.path.strip("/").split("/")
    return parts[1].casefold() if len(parts) == 2 and parts[0] == "people" else ""


def caption_fields(caption):
    if EXCLUDE.search(caption):
        return None
    building = bool(BUILDING.search(caption))
    facade = building and bool(FACADES.search(caption))
    angle = building and bool(ANGLES.search(caption))
    if building and (facade or angle or OUTDOOR.search(caption)):
        return "facade" if facade else "architecture", angle
    if OUTDOOR_DETAIL.search(caption):
        return "outdoor", False
    return None


def provenance(raw, caption, photo, category, angle):
    prompt = re.sub(r"^(?:(?:in|from) (?:this|the|given) (?:image|picture|photo)[, ]+)?(?:(?:we|i) (?:can |could )?see(?: that)?\s+)", "", caption, flags=re.I)
    return {
        "id": photo["ImageID"], "prompt": " ".join(prompt.split()[:45]), "caption": raw["caption"],
        "caption_annotator": raw["annotator_id"], "caption_license": "https://creativecommons.org/licenses/by/4.0/",
        "caption_source": CAPTION_SOURCE, "dataset": "Open Images V7", "dataset_source": IMAGE_SOURCE,
        "license": photo["License"], "source": photo["OriginalLandingURL"], "original_url": photo["OriginalURL"],
        "original_md5_b64": photo["OriginalMD5"],
        "creator": photo["Author"], "creator_profile": photo["AuthorProfileURL"], "creator_id": photo_account(photo),
        "title": photo["Title"], "category": category, "angled_view_caption": angle,
    }


def records(legacy, old_ids):
    captions = {}
    counts = Counter()
    with (legacy / "captions.jsonl").open() as stream:
        for line in stream:
            raw = json.loads(line)
            if raw["dataset_id"] != "open_images":
                continue
            caption = " ".join(raw["caption"].split())
            fields = caption_fields(caption)
            if fields or raw["image_id"] in old_ids:
                captions.setdefault(raw["image_id"], (raw, caption, fields))
            counts["narrative_rows"] += 1
    rows = {}
    with (legacy / "image-metadata.csv").open() as stream:
        for photo in csv.DictReader(stream):
            image_id = photo["ImageID"]
            if image_id not in captions or photo["Subset"] != "train":
                continue
            raw, caption, fields = captions[image_id]
            if photo["License"].split("://")[-1].rstrip("/") not in OPEN_LICENSES:
                continue
            if not all(photo[name].strip() for name in ("OriginalLandingURL", "OriginalURL", "Author")) or not photo_account(photo):
                continue
            rows[image_id] = provenance(raw, caption, photo, *(fields or ("excluded", False)))
    return rows, counts


def fingerprint(path):
    encoded = path.read_bytes()
    with Image.open(io.BytesIO(encoded)) as image:
        gray = image.convert("L")
        size = image.size
        crop = ImageOps.fit(gray, (32, 32), Image.Resampling.LANCZOS)
        pixels = np.asarray(crop, dtype=np.float32)
        low = cv2.dct(pixels)[:8, :8].ravel()[1:]
        dhash = np.asarray(crop.resize((9, 8)))
        digest = hashlib.sha256(encoded).hexdigest()
    return digest, size, low > np.median(low), (dhash[:, 1:] > dhash[:, :-1]).ravel()


def download(url):
    with urlopen(url, timeout=10) as stream:
        return stream.read(20_000_001)


def fetch(row, root):
    image_id = row["id"]
    path = root / "native" / f"{image_id}.jpg"
    record = path.with_suffix(".source")
    s3 = f"https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg"
    try:
        if not path.exists() or not record.exists():
            original = urlparse(row["original_url"])
            flickr = "https://live.staticflickr.com" + original.path
            urls = [flickr, s3] if (original.hostname or "").endswith(".staticflickr.com") else [s3]
            for url in urls:
                try:
                    blob = download(url)
                    if len(blob) > 20_000_000:
                        continue
                    if url != s3:
                        digest = base64.b64encode(hashlib.md5(blob, usedforsecurity=False).digest()).decode()
                        if digest != row["original_md5_b64"]:
                            continue
                    with Image.open(io.BytesIO(blob)) as raw:
                        image = ImageOps.exif_transpose(raw).convert("RGB")
                    if min(image.size) < 1024:
                        continue
                    image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
                    if min(image.size) < 1024:
                        continue
                    temporary = path.with_suffix(".partial")
                    image.save(temporary, format="JPEG", quality=93, subsampling=0)
                    temporary.replace(path)
                    record.write_text(url + "\n")
                    break
                except (OSError, ValueError):
                    continue
            else:
                return None
        return {**row, "download_url": record.read_text().strip(), "image": str(path.relative_to(root)),
                "image_preparation": "EXIF transpose, aspect preserved, downsample to fit 2048px, JPEG quality 93"}
    except (OSError, ValueError):
        return None


def filter_split(rows, root, exclude_hashes=()):
    kept, hashes, rejected = [], [], Counter()
    perceptual = np.empty((len(rows) + len(exclude_hashes), 63), dtype=bool)
    difference = np.empty((len(perceptual), 64), dtype=bool)
    for index, (phash, dhash) in enumerate(exclude_hashes):
        perceptual[index], difference[index] = phash, dhash
    index = len(exclude_hashes)
    fingerprints, sources = set(), set()
    photos_by_creator = Counter()
    for row in rows:
        if row["source"] in sources:
            rejected["duplicate_source"] += 1
            continue
        if photos_by_creator[row["creator_id"]] >= 55:
            rejected["creator_cap"] += 1
            continue
        try:
            digest, size, phash, dhash = fingerprint(root / row["image"])
        except (OSError, ValueError):
            rejected["missing_or_corrupt"] += 1
            continue
        matches = np.flatnonzero(np.count_nonzero(perceptual[:index] != phash, axis=1) <= 8)
        if digest in fingerprints or np.any(np.count_nonzero(difference[matches] != dhash, axis=1) <= 11):
            rejected["duplicate_or_near_duplicate"] += 1
            continue
        perceptual[index], difference[index] = phash, dhash
        index += 1
        photos_by_creator[row["creator_id"]] += 1
        sources.add(row["source"])
        fingerprints.add(digest)
        hashes.append((phash, dhash))
        kept.append({**row, "sha256": digest, "width": size[0], "height": size[1],
                     "phash": np.packbits(phash).tobytes().hex(), "dhash": np.packbits(dhash).tobytes().hex()})
    return kept, hashes, rejected


def summaries(rows):
    return {
        "rows": len(rows), "categories": dict(Counter(row["category"] for row in rows)),
        "angled_view_caption": sum(row["angled_view_caption"] for row in rows),
        "creators": len({row["creator_id"] for row in rows}),
        "licenses": dict(Counter(row["license"] for row in rows)),
        "native_1024": sum(min(row["width"], row["height"]) >= 1024 for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--native", type=int, default=2800)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--reuse-native", action="store_true", help="Finalize from previously verified download receipts.")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    (args.root / "native").mkdir(parents=True, exist_ok=True)
    old_train, old_validation = [read(args.legacy / f"{split}.jsonl") for split in ("train", "validation")]
    all_old = {r["id"]: r for r in [*old_train, *old_validation]}
    selected, counts = records(args.legacy, all_old)
    holdouts = [selected[row["id"]] for row in old_validation if row["id"] in selected]
    creators = {row["creator_id"] for row in holdouts}
    creator_names = {key(row["creator"]) for row in holdouts}
    titles = {title for row in holdouts for title in title_keys(row["title"])}
    counts.update({
        "legacy_train_rows": len(old_train), "legacy_val_rows": len(old_validation),
        "legacy_named_creator_overlap": len({r["creator"] for r in old_train} & {r["creator"] for r in old_validation}),
        "legacy_creator_profile_overlap": len({selected[r["id"]]["creator_id"] for r in old_train if r["id"] in selected} & creators),
        "legacy_ids_with_joined_attribution": len(all_old.keys() & selected.keys()),
    })

    def cached(row):
        path = args.legacy / all_old[row["id"]]["image"]
        return {**row, "image": os.path.relpath(path, args.root),
                "download_url": f"https://open-images-dataset.s3.amazonaws.com/train/{row['id']}.jpg",
                "image_preparation": "legacy 512px center crop and JPEG re-encode"}

    valid_train = []
    for row in selected.values():
        if row["creator_id"] in creators or key(row["creator"]) in creator_names:
            counts["holdout_creator_exclusions"] += 1
        elif title_keys(row["title"]) & titles:
            counts["holdout_title_exclusions"] += 1
        elif row["category"] != "excluded":
            valid_train.append(row)
    validation = [r for r in holdouts if r["category"] != "excluded"]
    validation.sort(key=lambda row: row["id"])
    cached_validation = [cached(r) for r in holdouts]
    screened_validation, holdout_hashes, _ = filter_split(cached_validation, args.root)
    scores, _, val_rejections = filter_split([cached(r) for r in validation], args.root)
    legacy_rows, _, legacy_rejected = filter_split(
        [cached(r) for r in valid_train if r["id"] in all_old], args.root, holdout_hashes,
    )
    rng = random.Random(261127)
    rng.shuffle(legacy_rows)
    if not args.native_only:
        write_manifest(args.root / "train-cached.jsonl", legacy_rows)
        write_manifest(args.root / "validation-cached.jsonl", scores)
    result = {"input_audit": dict(counts), "legacy_image_filter": dict(legacy_rejected),
              "validation_filter": dict(val_rejections), "screened_legacy_holdouts": len(screened_validation),
              "train_cached": summaries(legacy_rows), "validation_cached": summaries(scores)}
    (args.root / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if not args.native:
        return

    retrieved = []
    if args.reuse_native:
        validation_native = [row for row in validation if (args.root / "native" / f"{row['id']}.source").is_file()]
        validation_native = [row for row in (fetch(candidate, args.root) for candidate in validation_native) if row]
        validation_native, native_hashes, _ = filter_split(validation_native, args.root)
        write_manifest(args.root / "validation-native.jsonl", validation_native)
        for row in valid_train:
            if HELDOUT_LANDMARKS.search(row["title"] + " " + row["caption"]):
                continue
            if (args.root / "native" / f"{row['id']}.source").is_file():
                worked = fetch(row, args.root)
                if worked:
                    retrieved.append(worked)
    else:
        retrieved, native_hashes, validation_native = retrieve(args, validation, valid_train, all_old, rng)

    rng.shuffle(retrieved)
    native_rows, _, native_rejected = filter_split(retrieved, args.root, holdout_hashes + native_hashes)
    all_native_holdout_hashes = holdout_hashes + native_hashes
    native_ids = {row["id"] for row in native_rows}
    combined, _, combined_rejected = filter_split(
        native_rows + [row for row in legacy_rows if row["id"] not in native_ids],
        args.root, all_native_holdout_hashes,
    )
    rng.shuffle(combined)
    write_manifest(args.root / "train-native.jsonl", native_rows)
    write_manifest(args.root / "train.jsonl", combined)
    result.update({
        "train_native": summaries(native_rows), "validation_native": summaries(validation_native),
        "train_combined": summaries(combined), "native_filter": dict(native_rejected),
        "combined_filter": dict(combined_rejected), "native_reused_ids": len(native_ids & all_old.keys()),
        "native_new_ids": len(native_ids - all_old.keys()),
    })
    (args.root / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def retrieve(args, validation, valid_train, all_old, rng):
    retrieved = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        native_validation = [row for row in executor.map(lambda r: fetch(r, args.root), validation) if row]
        validation_native, native_hashes, _ = filter_split(native_validation, args.root)
        write_manifest(args.root / "validation-native.jsonl", validation_native)
        shares = {"facade": 0.57, "architecture": 0.18, "outdoor": 0.25}
        for category, share in shares.items():
            pool = [r for r in valid_train if r["category"] == category]
            rng.shuffle(pool)
            # Preserve a mix of newly selected photos and higher-resolution versions of eligible photos.
            old = [r for r in pool if r["id"] in all_old]
            new = [r for r in pool if r["id"] not in all_old]
            goal = round(share * args.native)
            for corpus, limit in ((old, round(goal * 0.45)), (new, round(goal * 0.55))):
                corpus.sort(key=lambda row: rng.random() / (3 if row["angled_view_caption"] else 1))
                taken = 0
                for start in range(0, len(corpus), 96):
                    batch = executor.map(lambda r: fetch(r, args.root), corpus[start:start + 96])
                    found = [row for row in batch if row]
                    retrieved.extend(found[:max(0, limit - taken)])
                    taken += len(found)
                    if taken >= limit:
                        break
                print(f"{category}: {min(taken, limit)}/{limit} native candidates [{len(retrieved)} total]", flush=True)

    return retrieved, native_hashes, validation_native


if __name__ == "__main__":
    main()
