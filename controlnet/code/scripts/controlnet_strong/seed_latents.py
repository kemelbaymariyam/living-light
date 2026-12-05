"""Copy cached latents for a manifest prefix that is identical to an existing cache (same image path and SHA-256)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def rows(path):
    return [json.loads(line) for line in Path(path).open()]


def main():
    src_manifest, src_prefix, dst_manifest, dst_prefix = map(Path, sys.argv[1:5])
    src, dst = rows(src_manifest), rows(dst_manifest)
    meta = json.loads(src_prefix.with_suffix(".json").read_text())
    n = len(src)
    if meta["manifest_sha256"] != hashlib.sha256(src_manifest.read_bytes()).hexdigest():
        raise SystemExit("source cache does not match source manifest")
    if any(src[i]["image"] != dst[i]["image"] or src[i]["sha256"] != dst[i]["sha256"] for i in range(n)):
        raise SystemExit("destination manifest prefix differs from source manifest")
    a = np.memmap(src_prefix.with_suffix(".f16"), dtype=np.float16, mode="r", shape=(n, meta["elements"]))
    b = np.memmap(dst_prefix.with_suffix(".f16"), dtype=np.float16, mode="w+", shape=(len(dst), meta["elements"]))
    b[:n] = a[:]
    b.flush()
    dst_prefix.with_suffix(".progress").write_text(json.dumps(
        {"manifest_sha256": hashlib.sha256(dst_manifest.read_bytes()).hexdigest(), "done": n}))
    print(f"copied {n} of {len(dst)} rows")


if __name__ == "__main__":
    main()
