"""
llmanim.cli
===========

Command-line interface::

    llmanim list                      # show the bundled demo videos
    llmanim demo attention            # render one (low quality, fast)
    llmanim demo attention -q h       # 1080p
    llmanim demo attention --no-latex # force the no-LaTeX renderer
    llmanim doctor                    # check ffmpeg / LaTeX / Pango / Manim

Demos ship *inside* the wheel, so ``pip install llmanim`` is all you need.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

from llmanim import __version__

# manim quality flag -> (label, resolution)
QUALITIES = {
    "l": ("low", "480p15"),
    "m": ("medium", "720p30"),
    "h": ("high", "1080p60"),
    "p": ("2k", "1440p60"),
    "k": ("4k", "2160p60"),
}


class Demo(NamedTuple):
    key: str          # short name used on the command line
    filename: str     # file inside llmanim/examples
    scene: str        # Scene class to render
    title: str
    aliases: tuple


DEMOS: List[Demo] = [
    Demo("token", "01_what_is_a_token.py", "WhatIsAToken",
         "What is a token? (tokenization basics)", ("1", "tokens", "tokenization")),
    Demo("embeddings", "02_token_embeddings.py", "TokenEmbeddings",
         "Token embeddings (embedding lookup)", ("2", "embedding")),
    Demo("attention", "03_attention_mechanism.py", "AttentionMechanism",
         "Attention mechanism (Q, K, V and softmax)", ("3",)),
    Demo("multihead", "04_multi_head_attention.py", "MultiHeadAttention",
         "Multi-head attention", ("4", "multi-head", "mha")),
    Demo("forward", "05_full_forward_pass.py", "FullForwardPass",
         "A complete transformer forward pass", ("5", "forward-pass", "full")),
    Demo("sample", "sample.py", "MyTransformerScene",
         "Tiny quick-start scene (renders in seconds)", ("quickstart", "hello")),
]


def examples_dir() -> Path:
    return Path(__file__).resolve().parent / "examples"


def find_demo(name: str) -> Optional[Demo]:
    name = name.lower().strip().removesuffix(".py")  # str.removesuffix: Python 3.9+
    for d in DEMOS:
        if name == d.key or name in d.aliases or name == d.scene.lower() \
                or name == Path(d.filename).stem:
            return d
    return None


# ─────────────────────────────────────────────
# doctor
# ─────────────────────────────────────────────

def _check(label: str, ok: bool, detail: str = "", required: bool = True) -> bool:
    mark = "OK  " if ok else ("FAIL" if required else "WARN")
    line = f"  [{mark}] {label}"
    if detail:
        line += f"  - {detail}"
    print(line)
    return ok or not required


def _install_hint(what: str) -> str:
    system = platform.system()
    hints: Dict[str, Dict[str, str]] = {
        "ffmpeg": {
            "Darwin": "brew install ffmpeg",
            "Linux": "sudo apt install ffmpeg",
            "Windows": "winget install ffmpeg   (or: choco install ffmpeg)",
        },
        "pango": {
            "Darwin": "brew install cairo pango pkg-config",
            "Linux": "sudo apt install libcairo2-dev libpango1.0-dev pkg-config python3-dev",
            "Windows": "pip install manim usually bundles wheels; update pip first",
        },
        "latex": {
            "Darwin": "brew install --cask mactex-no-gui   (optional)",
            "Linux": "sudo apt install texlive-latex-extra texlive-fonts-extra "
                     "texlive-science dvisvgm   (optional)",
            "Windows": "install MiKTeX from https://miktex.org   (optional)",
        },
    }
    return hints.get(what, {}).get(system, "see https://docs.manim.community")


def cmd_doctor(_args: argparse.Namespace) -> int:
    import llmanim

    print(f"llmanim {__version__}  |  Python {platform.python_version()}  "
          f"|  {platform.system()} {platform.machine()}\n")
    ok = True

    ok &= _check("Python >= 3.9", sys.version_info >= (3, 9), platform.python_version())

    try:
        import manim

        ok &= _check("manim", True, manim.__version__)
    except Exception as exc:  # noqa: BLE001
        ok &= _check("manim", False, f"import failed: {exc}")

    try:
        import manimpango  # noqa: F401

        ok &= _check("Pango / Cairo (text rendering)", True)
    except Exception as exc:  # noqa: BLE001
        ok &= _check("Pango / Cairo (text rendering)", False,
                     f"{exc}\n         fix: {_install_hint('pango')}")

    ff = shutil.which("ffmpeg")
    ok &= _check("ffmpeg (video encoding)", bool(ff), ff or
                 f"not found\n         fix: {_install_hint('ffmpeg')}")

    has_latex = bool(shutil.which("latex"))
    has_dvisvgm = bool(shutil.which("dvisvgm"))
    _check("LaTeX", has_latex, shutil.which("latex") or "not found (optional)",
           required=False)
    _check("dvisvgm", has_dvisvgm, shutil.which("dvisvgm") or "not found (optional)",
           required=False)

    mode = llmanim.get_latex_mode()
    active = llmanim.is_fallback_active()
    print()
    if active:
        print(f"  Math rendering : no-LaTeX mode (Pango/Unicode)  [LLMANIM_LATEX={mode}]")
        if not (has_latex and has_dvisvgm):
            print("                   Everything works without LaTeX; formulas are drawn as\n"
                  "                   Unicode text (e.g. QKᵀ/√dₖ). For true typesetting:")
            print(f"                   {_install_hint('latex')}")
    else:
        print(f"  Math rendering : LaTeX  [LLMANIM_LATEX={mode}]")

    print()
    if ok:
        print("All required checks passed. Try:  llmanim demo sample")
        return 0
    print("Some required checks failed - fix the items marked FAIL above.")
    return 1


# ─────────────────────────────────────────────
# list / demo
# ─────────────────────────────────────────────

def cmd_list(_args: argparse.Namespace) -> int:
    print("Bundled demos (run with: llmanim demo <name>)\n")
    for d in DEMOS:
        print(f"  {d.key:<11} {d.title}")
    print("\nOptions: -q l|m|h|p|k   --no-latex   --open   --out DIR")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    demo = find_demo(args.name)
    if demo is None:
        names = ", ".join(d.key for d in DEMOS)
        print(f"Unknown demo '{args.name}'. Available: {names}", file=sys.stderr)
        return 2

    path = examples_dir() / demo.filename
    if not path.exists():  # pragma: no cover - indicates a broken install
        print(f"Demo file missing from install: {path}", file=sys.stderr)
        return 2

    out_dir = Path(args.out).resolve()
    cmd = [
        sys.executable, "-m", "manim", "render",
        f"-q{args.quality}",
        "--media_dir", str(out_dir),
    ]
    if args.open:
        cmd.append("-p")
    cmd += [str(path), demo.scene]

    env = os.environ.copy()
    if args.no_latex:
        env["LLMANIM_LATEX"] = "off"

    print(f"Rendering '{demo.key}' ({demo.title}) at {QUALITIES[args.quality][1]} ...")
    if args.dry_run:
        print("  " + " ".join(cmd))
        return 0

    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found - run `llmanim doctor` for install help.", file=sys.stderr)
        return 1

    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        print("\nRender failed. Run `llmanim doctor` to check your setup, or retry "
              "with --no-latex.", file=sys.stderr)
        return rc

    video = out_dir / "videos" / path.stem / QUALITIES[args.quality][1] / f"{demo.scene}.mp4"
    print(f"\nDone: {video}" if video.exists() else f"\nDone. Output in {out_dir}")
    return 0


# ─────────────────────────────────────────────
# spec commands: render / validate / schema / blocks / init
# ─────────────────────────────────────────────

TEMPLATES = {"attention": "attention.yaml", "stats": "stats.yaml", "llm": "llm_tour.yaml", "interp": "interp.yaml"}


def _specs_dir() -> Path:
    return Path(__file__).resolve().parent / "specs"


def _load_or_exit(path: str):
    from llmanim.spec import SpecError, load_spec, validate_spec

    try:
        spec = load_spec(path)
    except SpecError as exc:
        print("\n".join(exc.errors), file=sys.stderr)
        return None, 2
    errs = validate_spec(spec)
    if errs:
        print(f"{path}: {len(errs)} problem(s)", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return None, 2
    return spec, 0


def cmd_validate(args: argparse.Namespace) -> int:
    spec, rc = _load_or_exit(args.spec)
    if rc:
        return rc
    n = len(spec["scenes"])
    kinds = ", ".join(sorted({d["type"] for d in spec["scenes"]}))
    print(f"OK: {n} scene{'s' if n != 1 else ''} ({kinds})")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    from llmanim.spec import SpecError, render

    try:
        res = render(args.spec, out=args.out, quality=args.quality, fmt=args.format,
                     latex="off" if args.no_latex else None, only=args.only, srt=not args.no_srt)
    except SpecError as exc:
        print(f"{args.spec}: {len(exc.errors)} problem(s)", file=sys.stderr)
        for e in exc.errors:
            print(f"  - {e}", file=sys.stderr)
        return 2
    print(f"Video      : {res.video}  ({res.duration:.1f}s)")
    if res.srt:
        print(f"Subtitles  : {res.srt}")
    if res.transcript:
        print(f"Transcript : {res.transcript}")
    if res.chapters:
        print(f"Chapters   : {res.chapters}")
    return 0


def cmd_schema(args: argparse.Namespace) -> int:
    import json

    from llmanim.spec import json_schema, markdown_reference

    print(markdown_reference() if args.markdown else json.dumps(json_schema(), indent=2, ensure_ascii=False))
    return 0


def cmd_blocks(args: argparse.Namespace) -> int:
    import json

    import llmanim.spec  # noqa: F401
    from llmanim.spec import registry as R

    if args.name:
        bd = R.BLOCKS.get(args.name)
        if bd is None:
            import difflib

            close = difflib.get_close_matches(args.name, R.BLOCKS, n=2)
            print(f"Unknown scene type '{args.name}'." + (f" Did you mean {' or '.join(close)}?" if close else ""),
                  file=sys.stderr)
            return 2
        print(f"{bd.name} - {bd.doc}\n")
        for p in bd.params:
            dflt = "required" if p.required else f"default {p.default!r}"
            ch = f" one of {list(p.choices)}" if p.choices else ""
            print(f"  {p.name:<14} {p.kind:<10} {dflt}{ch}\n                 {p.doc}")
        print("\nExample:\n" + json.dumps(bd.example, indent=2, ensure_ascii=False))
        return 0
    groups = {}
    for bd in R.BLOCKS.values():
        groups.setdefault(bd.group, []).append(bd)
    for g, items in groups.items():
        print(f"{g}:")
        for bd in items:
            print(f"  {bd.name:<20} {bd.doc.split('.')[0]}")
    print("\nDetails: llmanim blocks <name>     Full reference: llmanim schema --markdown")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    src = _specs_dir() / TEMPLATES[args.template]
    dest = Path(args.out or f"{args.template}.yaml")
    if dest.exists() and not args.force:
        print(f"{dest} already exists (use --force to overwrite).", file=sys.stderr)
        return 1
    dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Wrote {dest}. Next:  llmanim render {dest} -q l")
    return 0


# ─────────────────────────────────────────────
# entry point
# ─────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llmanim",
        description="LLManim - Manim components for LLM & Transformer explainer videos.",
    )
    p.add_argument("--version", action="version", version=f"llmanim {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    sub.add_parser("list", help="list bundled demo videos").set_defaults(func=cmd_list)
    sub.add_parser("doctor", help="check ffmpeg / LaTeX / Pango / Manim").set_defaults(
        func=cmd_doctor
    )

    d = sub.add_parser("demo", help="render a bundled demo video")
    d.add_argument("name", help="demo name (see `llmanim list`)")
    d.add_argument("-q", "--quality", choices=sorted(QUALITIES), default="l",
                   help="l=480p (default) m=720p h=1080p p=2k k=4k")
    d.add_argument("--no-latex", action="store_true",
                   help="render math without a LaTeX install (Pango/Unicode)")
    d.add_argument("-p", "--open", action="store_true", help="open the video when done")
    d.add_argument("-o", "--out", default="llmanim_output",
                   help="output directory (default: ./llmanim_output)")
    d.add_argument("--dry-run", action="store_true",
                   help="print the manim command instead of running it")
    d.set_defaults(func=cmd_demo)

    r = sub.add_parser("render", help="render a JSON/YAML video spec to mp4 (+ subtitles)")
    r.add_argument("spec", help="path to a .yaml/.yml/.json spec")
    r.add_argument("-q", "--quality", choices=sorted(QUALITIES), default="l")
    r.add_argument("-f", "--format", choices=["landscape", "vertical", "square"],
                   help="override the spec's format (vertical = 9:16 for Shorts/Reels)")
    r.add_argument("-o", "--out", default="llmanim_output")
    r.add_argument("--only", type=int, metavar="N", help="render only scene number N (0-based), for fast iteration")
    r.add_argument("--no-latex", action="store_true", help="force the no-LaTeX math renderer")
    r.add_argument("--no-srt", action="store_true", help="do not write the .srt/.txt files")
    r.set_defaults(func=cmd_render)

    v = sub.add_parser("validate", help="check a spec without rendering")
    v.add_argument("spec")
    v.set_defaults(func=cmd_validate)

    sc = sub.add_parser("schema", help="print the JSON Schema (or --markdown reference) for specs")
    sc.add_argument("--markdown", action="store_true", help="human/LLM-readable reference instead of JSON Schema")
    sc.set_defaults(func=cmd_schema)

    b = sub.add_parser("blocks", help="list scene types, or show one in detail")
    b.add_argument("name", nargs="?")
    b.set_defaults(func=cmd_blocks)

    i = sub.add_parser("init", help="write a starter spec you can edit")
    i.add_argument("template", nargs="?", default="attention", choices=sorted(TEMPLATES))
    i.add_argument("-o", "--out")
    i.add_argument("--force", action="store_true")
    i.set_defaults(func=cmd_init)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except BrokenPipeError:   # e.g. `llmanim blocks | head`: the reader left, which is fine
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError):
            pass
        return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
