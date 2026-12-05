"""Add the time-of-day clock to a finished clean film (rendered with cycle2.py --hud none).

The clock is drawn on the decoded frames and the film is re-encoded with the same H.264 settings, so the
master stays text-free and the clock version takes minutes, not a re-render.

    python tools/film_clock.py IN.mp4 OUT.mp4 --start 8 --hours 24 [--crf 14]
"""
import argparse, os, sys

import imageio.v3 as iio
import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, os.path.join(HERE, "..", "src", "v2"))
import cycle2  # noqa: E402  (clock() and the H264 writer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--start", type=float, default=0.0, help="clock time of the first frame (h)")
    ap.add_argument("--hours", type=float, default=24.0, help="hours of day the film covers")
    ap.add_argument("--crf", type=int, default=14)
    a = ap.parse_args()
    meta = imageio_ffmpeg.read_frames(a.src).__next__()
    fps, (w, h) = meta["fps"], meta["size"]
    n = int(round(meta["duration"] * fps))
    out = cycle2.H264(a.dst, fps, (w, h), a.crf)
    for i, f in enumerate(iio.imiter(a.src, plugin="FFMPEG")):
        t = a.start + a.hours * i / n
        out.write(cycle2.clock(f[..., ::-1].copy(), t))          # clock() and the writer take BGR, like OpenCV
    out.release()
    print(f"{i + 1} frames -> {a.dst} ({os.path.getsize(a.dst) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
