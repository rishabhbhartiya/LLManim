#!/usr/bin/env python3
"""
Preview a video spec before committing to a slow high-quality render.

    python scripts/preview.py my_video.yaml                    # whole video, low quality
    python scripts/preview.py my_video.yaml --only 3           # just scene 3 (fast iteration)
    python scripts/preview.py my_video.yaml --format vertical  # check the 9:16 layout

What it does, in order:
  1. validates the spec (every problem is listed at once, with fixes)
  2. renders at low quality (480p) - fast
  3. writes a contact sheet: one frame per scene. LOOK AT IT (open the PNG) before the final render
  4. lints for scenes that use built-in made-up data, so the narration can say so honestly
  5. checks the length against the format
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# words that tell the viewer the numbers are not measurements
HONEST = re.compile(r"illustrat|toy|example|simulat|made[- ]up|sample|synthetic|hypothetical|schematic|"
                    r"for instance|imagine|suppose|typical", re.I)


def illustrative_scenes(spec):
    """[(index, type, reason)] for scenes that draw on built-in or invented data."""
    out = []
    for i, d in enumerate(spec.get("scenes", [])):
        t = d.get("type")
        reason = None
        if t == "logit_lens" and d.get("probs") is None and not d.get("model"):
            reason = "the probabilities are an invented curve, not measured from a model"
        elif t == "scaling_law" and d.get("points") is None:
            reason = "the points are generated from an assumed exponent, not real measurements"
        elif t == "quantization":
            reason = "the weights are random sample values (the rounding itself is real)"
        elif t in ("regression", "histogram", "bayes_update") and d.get("generate"):
            reason = "the data is simulated"
        elif t == "attention" and d.get("weights", "auto") == "auto" and not d.get("model"):
            reason = "the attention weights are invented, not from a trained model"
        elif t in ("speculative_decoding", "preference_pairs", "sampling"):
            reason = "the tokens, scores and probabilities are example values"
        elif t in ("optimizer_race", "gradient_descent"):
            reason = "it runs on a toy loss function, not a real network"
        elif t == "embedding_space" and not d.get("points"):
            reason = "the point positions are schematic, not real embeddings"
        elif t == "model_comparison":
            reason = "the table uses figures built into the library; check them against current sources"
        if reason:
            text = " ".join(str(d.get(k, "")) for k in ("narration", "heading", "text"))
            out.append((i, t, reason, bool(HONEST.search(text))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--format", choices=["landscape", "vertical", "square"])
    ap.add_argument("--only", type=int, metavar="N", help="render only scene N (0-based)")
    ap.add_argument("--quality", default="l", choices=list("lmhpk"))
    ap.add_argument("-o", "--out", default="preview_out")
    ap.add_argument("--cols", type=int, default=3)
    a = ap.parse_args()

    try:
        from llmanim.spec import SpecError, load_spec, render, validate_spec
    except ImportError:
        print("llmanim is not installed. Run:  python scripts/setup_env.py", file=sys.stderr)
        return 3

    try:
        spec = load_spec(a.spec)
    except SpecError as e:
        print("\n".join(e.errors), file=sys.stderr)
        return 2
    errs = validate_spec(spec)
    if errs:
        print(f"{a.spec}: {len(errs)} problem(s) - fix them all, then run again", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 2
    n = len(spec["scenes"])
    print(f"valid: {n} scene(s)")

    try:
        res = render(a.spec, out=a.out, quality=a.quality, fmt=a.format, only=a.only)
    except SpecError as e:                     # preflight problems (missing files, missing extras)
        print("\n".join(f"  - {x}" for x in e.errors), file=sys.stderr)
        return 2
    print(f"video   : {res.video}  ({res.duration:.1f}s)")
    for label, path in (("subs    ", res.srt), ("chapters", res.chapters)):
        if path:
            print(f"{label}: {path}")

    from contact_sheet import frame_times, make_sheet, parse_chapters

    chapters = parse_chapters(res.chapters) if res.chapters else None
    sheet = os.path.join(a.out, "contact_sheet.png")
    make_sheet(str(res.video), frame_times(str(res.video), chapters), sheet, cols=a.cols)
    print(f"sheet   : {sheet}   <- open this and check every tile")

    fmt = a.format or spec.get("format", "landscape")
    notes = []
    if a.only is None:
        if fmt == "vertical" and res.duration > 60:
            notes.append(f"{res.duration:.0f}s is longer than a YouTube Short / Reel (60s); trim scenes or split it")
        if res.duration > 300:
            notes.append(f"{res.duration / 60:.1f} min is long; render time grows with length - consider splitting")
        scenes = spec["scenes"]
        if n > 1 and not any(s.get("narration") for s in scenes):
            notes.append("no scene has narration, so there are no subtitles or timing; add narration for a watchable explainer")
    for i, t, why, ok in illustrative_scenes(spec):
        if a.only is not None and i != a.only:
            continue
        if not ok:
            notes.append(f"scene {i} ({t}): {why}. Say so in the narration (e.g. 'illustrative' / 'toy example') "
                         f"or supply real data, so viewers are not misled")
    if notes:
        print("\nbefore you finish:")
        for x in notes:
            print(f"  ! {x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
