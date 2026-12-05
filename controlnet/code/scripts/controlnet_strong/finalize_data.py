"""Build Stage 1/2 manifests: convert the audited 7,346-row team manifest, add new downloads,
dedupe by pHash+dHash (within set and against every held-out set), and write SOURCES/audit files."""
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from prepare_fresh import fingerprint
from select_data import DENOISING, FRESH, HELDOUT_MANIFESTS, LEGACY, ROOT, read_jsonl

ATTRIBUTION = ("id", "prompt", "caption", "caption_annotator", "caption_license", "caption_source", "dataset",
               "dataset_source", "license", "source", "original_url", "original_md5_b64", "creator",
               "creator_profile", "creator_id", "title", "category", "download_url")


def to_u64(hex_text):
    return int(hex_text, 16)


def pack(phash, dhash):
    return int(np.packbits(phash).tobytes().hex(), 16), int(np.packbits(dhash).tobytes().hex(), 16)


class Deduper:
    def __init__(self, capacity=200_000):
        self.p = np.empty(capacity, dtype=np.uint64)
        self.d = np.empty(capacity, dtype=np.uint64)
        self.sources = []

    def add(self, phash, dhash, source):
        n = len(self.sources)
        self.p[n], self.d[n] = np.uint64(phash), np.uint64(dhash)
        self.sources.append(source)

    def match(self, phash, dhash):
        """Same rule as prepare_fresh.filter_split: pHash distance <= 8 and dHash distance <= 11."""
        n = len(self.sources)
        if not n:
            return None
        near = np.bitwise_count(self.p[:n] ^ np.uint64(phash)) <= 8
        near &= np.bitwise_count(self.d[:n] ^ np.uint64(dhash)) <= 11
        hits = np.flatnonzero(near)
        return self.sources[hits[0]] if len(hits) else None


def heldout_hashes(deduper):
    count = 0
    for path in HELDOUT_MANIFESTS:
        for row in read_jsonl(path):
            if "phash" in row:
                deduper.add(to_u64(row["phash"]), to_u64(row["dhash"]), f"heldout:{path.name}:{row['id']}")
            else:
                image = path.parent / row["image"]
                _, _, phash, dhash = fingerprint(image)
                deduper.add(*pack(phash, dhash), f"heldout:{path.name}:{row['id']}")
            count += 1
    return count


def legacy_rows(root, deduper, counts):
    """Convert the audited team manifest; non-512 images get a 512 center crop under data/legacy512."""
    out = []
    (root / "legacy512").mkdir(exist_ok=True)
    for row in read_jsonl(FRESH / "train.jsonl"):
        source = (FRESH / row["image"]).resolve()
        match = deduper.match(to_u64(row["phash"]), to_u64(row["dhash"]))
        if match:
            counts["legacy_dropped_near_duplicate"] += 1
            continue
        new = {k: row[k] for k in ATTRIBUTION if k in row}
        new["category"] = {"facade": "architecture", "outdoor": "landscape"}.get(row["category"], row["category"])
        new["team_category"] = row["category"]
        if row["width"] == 512 and row["height"] == 512:
            new.update({"image": os.path.relpath(source, root), "orig_size": [512, 512], "crop_top_left": [0, 0],
                        "image_preparation": row.get("image_preparation", "legacy 512px center crop")})
        else:
            target = root / "legacy512" / f"{row['id']}.jpg"
            with Image.open(source) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            width, height = image.size
            scale = 512 / min(width, height)
            resized = (max(512, round(width * scale)), max(512, round(height * scale)))
            left, top = (resized[0] - 512) // 2, (resized[1] - 512) // 2
            if not target.exists():
                image.resize(resized, Image.Resampling.LANCZOS).crop((left, top, left + 512, top + 512)).save(
                    target, format="JPEG", quality=95, subsampling=2)
            new.update({"image": os.path.relpath(target, root), "orig_size": [height, width],
                        "crop_top_left": [top, left],
                        "image_preparation": "team native image -> LANCZOS short side 512, center crop, JPEG q95"})
            new["image_1024_source"] = os.path.relpath(source, root)
        new.update({"sha256": row["sha256"], "phash": row["phash"], "dhash": row["dhash"], "origin": "team-train.jsonl"})
        deduper.add(to_u64(row["phash"]), to_u64(row["dhash"]), f"train:{row['id']}")
        out.append(new)
    return out


def new_rows(root, deduper, counts):
    downloads = {r["id"]: r for r in read_jsonl(root / "downloads.jsonl")}
    counts.update(Counter("download_" + r["status"] for r in downloads.values()))
    stage1, stage2 = [], []
    for row in read_jsonl(root / "candidates.jsonl"):
        record = downloads.get(row["id"])
        if not record or record["status"] != "ok":
            continue
        path = root / record["image"]
        digest, _, phash, dhash = fingerprint(path)
        packed = pack(phash, dhash)
        match = deduper.match(*packed)
        if match:
            counts["new_dropped_near_duplicate_" + match.split(":")[0]] += 1
            continue
        deduper.add(*packed, f"train:{row['id']}")
        crop = record["crop_512"]
        new = {k: row[k] for k in ATTRIBUTION}
        new.update({"image": record["image"], "orig_size": [record["download_height"], record["download_width"]],
                    "crop_top_left": [crop["top"], crop["left"]],
                    "image_preparation": "Open Images S3 download, EXIF transpose, LANCZOS short side 512, center crop, JPEG q95 4:2:0",
                    "download_sha256": record["download_sha256"], "sha256": digest,
                    "phash": f"{packed[0]:016x}", "dhash": f"{packed[1]:016x}", "origin": "controlnet-strong download",
                    "people_or_animals_in_caption": row["people_or_animals_in_caption"]})
        stage1.append(new)
        if record.get("image_1024"):
            c2 = record["crop_1024"]
            stage2.append({**new, "image": record["image_1024"], "size": c2["size"],
                           "orig_size": [record["download_height"], record["download_width"]],
                           "crop_top_left": [c2["top"], c2["left"]],
                           "sha256": hashlib.sha256((root / record["image_1024"]).read_bytes()).hexdigest(),
                           "image_preparation": "Open Images S3 download, EXIF transpose, LANCZOS downscale (never upscale) to cover 1024x768/768x1024, center crop, JPEG q95 4:2:0"})
    return stage1, stage2


def write(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def summary(rows):
    return {"rows": len(rows), "categories": dict(Counter(r["category"] for r in rows)),
            "creators": len({r["creator_id"] for r in rows}), "licenses": dict(Counter(r["license"] for r in rows)),
            "caption_licenses": dict(Counter(r["caption_license"] for r in rows))}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "outputs/controlnet-strong/data")
    cli.add_argument("--legacy-only", action="store_true")
    args = cli.parse_args()
    counts = Counter()
    deduper = Deduper()
    counts["heldout_rows_hashed"] = heldout_hashes(deduper)
    legacy = legacy_rows(args.root, deduper, counts)
    if args.legacy_only:
        write(args.root / "train-512-legacy.jsonl", legacy)
        print(json.dumps({"legacy": summary(legacy), "counts": counts}), flush=True)
        return
    stage1_new, stage2 = new_rows(args.root, deduper, counts)
    stage1 = legacy + stage1_new
    write(args.root / "train-512.jsonl", stage1)
    write(args.root / "train-1024.jsonl", stage2)
    images = [args.root / r["image"] for r in stage1_new] + [args.root / r["image"] for r in stage2]
    audit = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "counts": dict(counts),
             "stage1": summary(stage1), "stage1_new": summary(stage1_new), "stage1_legacy": summary(legacy),
             "stage2": summary(stage2), "new_image_bytes": sum(p.stat().st_size for p in images),
             "heldout_manifests": [str(p.relative_to(ROOT)) for p in HELDOUT_MANIFESTS] + [str(DENOISING.relative_to(ROOT))],
             "dedupe_rule": "pHash Hamming <= 8 and dHash Hamming <= 11 (scripts/controlnet_canny/prepare_fresh.py)"}
    (args.root / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
