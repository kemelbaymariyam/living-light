"""Summarize probes/history.json, training/metrics.jsonl and logs/gpu.csv as Markdown (stdout)."""
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/controlnet-strong"
# Phase boundaries in images seen (see logs/decisions.log).
PHASES = [(0, "start"), (100_000, "1"), (108_004, "2"), (150_020, "3a"), (10**9, "3b")]


def phase(images, step):
    if step == 0:
        return "start"
    for bound, name in PHASES[1:]:
        if images <= bound:
            return name
    return "?"


def parse(ts):
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")


def main():
    history = json.loads((RUN / "probes/history.json").read_text())
    base = json.loads((RUN / "probes/baseline/scores.json").read_text())
    print("| step | stage | images seen | control score | drawings | held-out photos | kaist | contact sheet |")
    print("|---:|---:|---:|---:|---:|---:|---:|---|")
    g = base["control_by_group"]
    print(f"| plain SDXL | – | – | {base['control_score']:+.4f} | {g['drawing']:+.4f} | {g['heldout']:+.4f} | "
          f"{g['kaist']:+.4f} | `probes/baseline/` |")
    for h in history:
        g = h["control_by_group"]
        stage = phase(h["images_seen"], h["step"])
        print(f"| {h['step']} | {stage} | {h['images_seen']:,} | {h['control_score']:+.4f} | {g['drawing']:+.4f} | "
              f"{g['heldout']:+.4f} | {g['kaist']:+.4f} | `{Path(h['sheet']).relative_to(RUN)}` |")
    metrics = [json.loads(line) for line in (RUN / "training/metrics.jsonl").open()]
    with (RUN / "logs/gpu.csv").open() as stream:
        gpu = [(parse(r[0]), float(r[1]), float(r[2])) for r in list(csv.reader(stream))[1:]]
    print()
    groups = {}
    for m in metrics:
        groups.setdefault(phase(m["images_seen"], m["step"]), []).append(m)
    for stage, rows in groups.items():
        steady = [m for m in rows if m["step"] % 20 == 0]
        if not steady:
            continue
        rates = [m["images_per_s"] for m in steady]
        utils = [m["gpu_util_mean"] for m in steady if m.get("gpu_util_mean") is not None]
        first, last = parse(rows[0]["utc"]), parse(rows[-1]["utc"])
        window = [u for t, u, mem in gpu if first <= t <= last]
        resident = [u for t, u, mem in gpu if first <= t <= last and mem > 10_000]
        if not window or not resident:
            print(f"- Stage {stage}: in progress / too short for nvidia-smi samples")
            continue
        print(f"- Stage {stage}: images {rows[0]['images_seen']:,}→{rows[-1]['images_seen']:,}, logged {rows[0]['utc']} → {rows[-1]['utc']} "
              f"({(last - first).total_seconds() / 3600:.2f} h wall incl. probes/resume writes/pauses); "
              f"images/s median {statistics.median(rates):.2f} (20-update windows), "
              f"peak allocated {max(m['peak_gib'] for m in rows):.2f} GiB; in-process NVML util mean "
              f"{statistics.mean(utils):.1f}%; nvidia-smi every 2 min: mean {statistics.mean(window):.1f}% over "
              f"{len(window)} samples (all), {statistics.mean(resident):.1f}% over {len(resident)} samples with the "
              f"trainer resident (>10 GB used)")


if __name__ == "__main__":
    main()
