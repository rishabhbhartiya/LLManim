#!/usr/bin/env python3
"""
Turn a rendered video into one image with a frame from every scene, so you can LOOK at the result
(layout, overlaps, legibility) instead of trusting that "it rendered".

    python scripts/contact_sheet.py VIDEO.mp4 --chapters VIDEO.chapters.txt -o sheet.png

Frames are taken near the end of each scene, where the visual is complete. Without a chapters file
(single-scene renders) three frames are taken across the video.
"""
import argparse
import os
import re
import subprocess
import sys


def duration(video):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "csv=p=0", video]).decode().strip()
    return float(out)


def parse_chapters(path):
    """[(start_seconds, title)] from a YouTube-style chapters file."""
    out = []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*(?:(\d+):)?(\d{1,2}):(\d{2})\s+(.*)", line)
        if m:
            h, mi, s, title = m.groups()
            out.append((int(h or 0) * 3600 + int(mi) * 60 + int(s), title.strip()))
    return out


def frame_times(video, chapters=None, frac=0.85):
    """[(time_in_seconds, label)] - one per scene when chapters are known, else three across the video."""
    total = duration(video)
    if chapters and len(chapters) >= 2:
        starts = [c[0] for c in chapters] + [total]
        return [(starts[i] + (starts[i + 1] - starts[i]) * frac, chapters[i][1]) for i in range(len(chapters))]
    return [(total * f, f"{int(f * 100)}%") for f in (0.3, 0.6, 0.92)]


def make_sheet(video, times, out, cols=3, width=560):
    from PIL import Image, ImageDraw

    tiles = []
    for i, (t, label) in enumerate(times):
        tmp = f"{out}.tmp{i}.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", video, "-frames:v", "1", tmp],
                       check=True)
        im = Image.open(tmp).convert("RGB")
        os.remove(tmp)
        im = im.resize((width, int(im.height * width / im.width)))
        ImageDraw.Draw(im).text((8, 6), f"{i}: {label}"[:60], fill=(255, 220, 0))
        tiles.append(im)
    rows = -(-len(tiles) // cols)
    w, h = tiles[0].size
    sheet = Image.new("RGB", (w * cols, h * rows), (0, 0, 0))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet.save(out)
    return sheet.size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--chapters", help="the .chapters.txt written next to the video")
    ap.add_argument("-o", "--out", default="contact_sheet.png")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--width", type=int, default=560, help="width of each tile in pixels")
    a = ap.parse_args()
    chapters = parse_chapters(a.chapters) if a.chapters and os.path.exists(a.chapters) else None
    size = make_sheet(a.video, frame_times(a.video, chapters), a.out, a.cols, a.width)
    print(f"{a.out}  ({size[0]}x{size[1]})")


if __name__ == "__main__":
    sys.exit(main())
