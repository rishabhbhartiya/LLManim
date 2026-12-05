#!/usr/bin/env python3
"""
Render a LONG video in resumable pieces, then join them. Use this when
    estimated render time = video length x {l: 0.4, m: 0.7, h: 1.8}
would exceed the ~300 s a single shell command is allowed to run.

    python scripts/render_long.py parts my_video.yaml -q h -o out/ --budget 200   # run repeatedly until it says "all done"
    python scripts/render_long.py join  my_video.yaml -q h -o out/                # stitch the parts together

`parts` renders one scene at a time into out/parts_<q>/NN/ and stops once --budget seconds have passed; run it
again to continue (finished scenes are skipped). `join` concatenates the parts into <title>.mp4 and rebuilds the
subtitles (.srt), transcript (.txt) and YouTube chapters (.chapters.txt) with correct timing.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time


def part_dir(out, quality, i):
    return os.path.join(out, f"parts_{quality}", f"{i:02d}")


def cmd_parts(a):
    from llmanim.spec import SpecError, load_spec, render, validate_spec

    spec = load_spec(a.spec)
    errs = validate_spec(spec)
    if errs:
        print("\n".join(f"  - {e}" for e in errs), file=sys.stderr)
        return 2
    n = len(spec["scenes"])
    t0, done_now = time.time(), 0
    for i in range(n):
        d = part_dir(a.out, a.quality, i)
        if os.path.exists(os.path.join(d, "part.json")):
            continue
        if done_now and time.time() - t0 > a.budget:
            break
        t = time.time()
        try:
            res = render(a.spec, out=d, quality=a.quality, fmt=a.format, only=i)
        except SpecError as e:
            print("\n".join(f"  - {x}" for x in e.errors), file=sys.stderr)
            return 2
        json.dump({"index": i, "duration": res.duration, "video": str(res.video),
                   "srt": str(res.srt) if res.srt else None}, open(os.path.join(d, "part.json"), "w"))
        done_now += 1
        print(f"  scene {i + 1}/{n} ({spec['scenes'][i]['type']}): {res.duration:.1f}s video, rendered in {time.time() - t:.0f}s")
    finished = sum(os.path.exists(os.path.join(part_dir(a.out, a.quality, i), "part.json")) for i in range(n))
    if finished == n:
        print(f"all done ({n}/{n}). Now run:  python scripts/render_long.py join {a.spec} -q {a.quality} -o {a.out}")
    else:
        print(f"{finished}/{n} scenes done. Run the same command again to continue.")
    return 0


def _shift_srt(text, offset, start_no):
    def stamp(s):
        h, m, rest = s.split(":")
        sec, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000

    def fmt(t):
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    out, no = [], start_no
    for blk in re.split(r"\n\s*\n", text.strip()):
        m = re.match(r"\d+\s*\n(\S+) --> (\S+)\s*\n(.*)", blk, re.S)
        if m:
            out.append(f"{no}\n{fmt(stamp(m.group(1)) + offset)} --> {fmt(stamp(m.group(2)) + offset)}\n{m.group(3).strip()}\n")
            no += 1
    return out, no


def _stamp(t):
    t = int(round(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def cmd_join(a):
    from llmanim.spec import load_spec
    from llmanim.spec.runtime import _slug

    spec = load_spec(a.spec)
    n = len(spec["scenes"])
    parts = []
    for i in range(n):
        p = os.path.join(part_dir(a.out, a.quality, i), "part.json")
        if not os.path.exists(p):
            print(f"scene {i} has not been rendered yet; run the `parts` command first.", file=sys.stderr)
            return 2
        parts.append(json.load(open(p)))
    slug = _slug(spec.get("title", "llmanim-video"))
    listing = os.path.join(a.out, f"parts_{a.quality}", "concat.txt")
    with open(listing, "w") as f:
        for p in parts:
            f.write(f"file '{os.path.abspath(p['video'])}'\n")
    final = os.path.join(a.out, f"{slug}.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", final],
                   check=True)

    offset, no, srt_blocks, transcript, chapters = 0.0, 1, [], [], []
    for scene, p in zip(spec["scenes"], parts):
        title = scene.get("heading") or scene.get("text") or scene["type"].replace("_", " ").title()
        chapters.append(f"{_stamp(0.0 if not chapters else offset)} {title}")
        if p["srt"] and os.path.exists(p["srt"]):
            blocks, no = _shift_srt(open(p["srt"], encoding="utf-8").read(), offset, no)
            srt_blocks += blocks
            transcript += [re.sub(r"^\d+\n\S+ --> \S+\n", "", b).strip() for b in blocks]
        offset += p["duration"]
    if srt_blocks:
        open(os.path.join(a.out, f"{slug}.srt"), "w", encoding="utf-8").write("\n".join(srt_blocks))
        open(os.path.join(a.out, f"{slug}.txt"), "w", encoding="utf-8").write("\n\n".join(transcript) + "\n")
    if len(chapters) >= 2:
        open(os.path.join(a.out, f"{slug}.chapters.txt"), "w", encoding="utf-8").write("\n".join(chapters) + "\n")
    print(f"video    : {final}  ({offset:.1f}s, {n} scenes)")
    for ext in ("srt", "txt", "chapters.txt"):
        p = os.path.join(a.out, f"{slug}.{ext}")
        if os.path.exists(p):
            print(f"{ext:<9}: {p}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("parts", cmd_parts), ("join", cmd_join)):
        s = sub.add_parser(name)
        s.add_argument("spec")
        s.add_argument("-q", "--quality", default="h", choices=list("lmhpk"))
        s.add_argument("-o", "--out", default="long_out")
        s.add_argument("-f", "--format", choices=["landscape", "vertical", "square"])
        if name == "parts":
            s.add_argument("--budget", type=float, default=200, help="stop starting new scenes after this many seconds")
        s.set_defaults(fn=fn)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
