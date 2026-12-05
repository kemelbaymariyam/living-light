"""Re-download Stage-1 photos whose downloaded size allows a non-upscaled 1024x768 / 768x1024 crop and build
train-1024-all.jsonl (existing 3,600 crops + new ones). Verifies the re-download is byte-identical (SHA-256) to the
original download recorded in downloads.jsonl. Resumable: existing crop files are skipped.
"""
import argparse
import hashlib
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from select_data import ROOT, read_jsonl, stage2_crop

DATA = ROOT / "outputs/controlnet-strong/data"


def eligible(w, h):
    return (w >= 1024 and h >= 768) if w >= h else (w >= 768 and h >= 1024)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=24)
    cli.add_argument("--quality", type=int, default=95)
    args = cli.parse_args()
    downloads = {r["id"]: r for r in read_jsonl(DATA / "downloads.jsonl") if r["status"] == "ok"}
    stage1 = {r["id"]: r for r in read_jsonl(DATA / "train-512.jsonl") if r["origin"] == "controlnet-strong download"}
    existing = {r["id"]: r for r in read_jsonl(DATA / "train-1024.jsonl")}
    todo = [i for i, r in downloads.items() if i in stage1 and i not in existing
            and eligible(r["download_width"], r["download_height"])]
    print(f"existing 1024 rows {len(existing)}, to fetch {len(todo)}", flush=True)
    log_path = DATA / "downloads-1024.jsonl"
    done = {r["id"]: r for r in read_jsonl(log_path)} if log_path.exists() else {}
    lock = threading.Lock()

    def fetch(image_id):
        if image_id in done:
            return
        record = downloads[image_id]
        url = stage1[image_id]["download_url"]
        out = {"id": image_id}
        for attempt in range(4):
            try:
                with urlopen(Request(url, headers={"User-Agent": "python-urllib"}), timeout=20) as stream:
                    blob = stream.read(30_000_001)
                break
            except OSError as exc:
                out["error"] = f"{type(exc).__name__}: {str(exc)[:60]}"
                time.sleep(1.5 * 3 ** attempt)
        else:
            out["status"] = "download_failed"
            blob = None
        if blob is not None:
            if hashlib.sha256(blob).hexdigest() != record["download_sha256"]:
                out["status"] = "sha256_mismatch"
            else:
                with Image.open(io.BytesIO(blob)) as raw:
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                crop, info = stage2_crop(image)
                if crop is None:
                    out["status"] = "not_eligible"
                else:
                    path = DATA / "images1024" / f"{image_id}.jpg"
                    buffer = io.BytesIO()
                    crop.save(buffer, format="JPEG", quality=args.quality, subsampling=2)
                    path.write_bytes(buffer.getvalue())
                    out.update({"status": "ok", "image_1024": str(path.relative_to(DATA)), "bytes_1024": buffer.tell(),
                                "crop_1024": {"size": list(crop.size), "resized": list(info[0]), "top": info[1],
                                              "left": info[2]}})
        with lock:
            done[image_id] = out
            with log_path.open("a") as stream:
                stream.write(json.dumps(out) + "\n")

    started = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        for start in range(0, len(todo), 960):
            list(pool.map(fetch, todo[start:start + 960]))
            ok = sum(1 for r in done.values() if r.get("status") == "ok")
            print(f"[{time.strftime('%H:%M:%S')}] {min(start + 960, len(todo))}/{len(todo)} ok={ok} "
                  f"elapsed={(time.monotonic() - started) / 60:.1f}min", flush=True)
    rows = list(existing.values())
    for image_id in todo:
        r = done.get(image_id, {})
        if r.get("status") != "ok":
            continue
        base = stage1[image_id]
        rows.append({**base, "image": r["image_1024"], "size": r["crop_1024"]["size"],
                     "crop_top_left": [r["crop_1024"]["top"], r["crop_1024"]["left"]],
                     "sha256": hashlib.sha256((DATA / r["image_1024"]).read_bytes()).hexdigest(),
                     "image_preparation": "Open Images S3 re-download (SHA-256 identical to the original download), "
                                          "EXIF transpose, LANCZOS downscale (never upscale) to cover 1024x768/768x1024, "
                                          f"center crop, JPEG q{args.quality} 4:2:0"})
    tmp = DATA / "train-1024-all.partial"
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(DATA / "train-1024-all.jsonl")
    statuses = {}
    for r in done.values():
        statuses[r.get("status")] = statuses.get(r.get("status"), 0) + 1
    print(json.dumps({"rows": len(rows), "new_status": statuses,
                      "new_bytes": sum(r.get("bytes_1024", 0) for r in done.values())}), flush=True)


if __name__ == "__main__":
    main()
