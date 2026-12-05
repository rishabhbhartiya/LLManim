#!/usr/bin/env python3
"""
Grab one full-resolution frame (optionally cropped and enlarged) so you can check small text.

    python scripts/frame.py VIDEO.mp4 --at 12.5 -o frame.png
    python scripts/frame.py VIDEO.mp4 --at 12.5 --crop 0.2,0.2,0.8,0.8 --zoom 2 -o zoom.png

The contact sheet shows layout; this shows legibility. Text that is faint, clipped or overlapping is easy
to miss in a thumbnail and obvious here. --crop takes fractions of the frame: left,top,right,bottom.
"""
import argparse
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--at", type=float, required=True, help="time in seconds")
    ap.add_argument("--crop", help="left,top,right,bottom as fractions, e.g. 0.2,0.2,0.8,0.8")
    ap.add_argument("--zoom", type=float, default=1.0, help="enlarge the (cropped) frame by this factor")
    ap.add_argument("-o", "--out", default="frame.png")
    a = ap.parse_args()

    from PIL import Image

    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{a.at:.2f}", "-i", a.video, "-frames:v", "1", a.out],
                   check=True)
    im = Image.open(a.out).convert("RGB")
    if a.crop:
        l, t, r, b = (float(x) for x in a.crop.split(","))
        w, h = im.size
        im = im.crop((int(l * w), int(t * h), int(r * w), int(b * h)))
    if a.zoom != 1.0:
        im = im.resize((int(im.width * a.zoom), int(im.height * a.zoom)), Image.LANCZOS)
    im.save(a.out)
    print(f"{a.out}  ({im.width}x{im.height})")


if __name__ == "__main__":
    sys.exit(main())
