"""Turn a validated spec into a Manim video (with subtitles and an .srt file)."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from manim import BOLD, DOWN, GREY_A, UP, FadeIn, FadeOut, Scene, Text, config, tempconfig

from llmanim.spec import registry as R
from llmanim.spec.io import SpecError, load_spec, validate_spec
from llmanim.spec.ui import wrap

QUALITY = {"l": (480, 15), "m": (720, 30), "h": (1080, 60), "p": (1440, 60), "k": (2160, 60)}
WORDS_PER_SECOND = 2.6


@dataclass
class RenderResult:
    video: Path
    srt: Optional[Path]
    transcript: Optional[Path]
    duration: float
    cues: List[Tuple[float, float, str]]
    chapters: Optional[Path] = None


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "llmanim-video"


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _stamp(t: float) -> str:
    t = int(round(t))
    h, rem = divmod(t, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def write_chapters(chapters, path: Path) -> None:
    """YouTube-style chapter list: paste it into the video description (first entry must be 00:00)."""
    lines = []
    for i, (t, title) in enumerate(chapters):
        lines.append(f"{_stamp(0.0 if i == 0 else t)} {title}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_srt(cues, path: Path) -> None:
    out = []
    for i, (a, b, text) in enumerate(cues, 1):
        out.append(f"{i}\n{_srt_time(a)} --> {_srt_time(max(b, a + 0.2))}\n{text}\n")
    path.write_text("\n".join(out), encoding="utf-8")


class SpecScene(Scene):
    """A Manim scene that plays every entry of ``spec['scenes']`` in order."""

    def __init__(self, spec: dict, base_dir: Optional[Path] = None, **kwargs):
        super().__init__(**kwargs)
        self.spec = spec
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.pace = float(spec.get("pace", 1.0))
        self.cues: List[Tuple[float, float, str]] = []
        self.chapters: List[Tuple[float, str]] = []
        fw, fh = config.frame_width, config.frame_height
        self.fw, self.fh = fw, fh
        self.area_w, self.area_h = fw * 0.92, fh * 0.62
        self.area_c = np.array([0, fh * 0.03, 0])

    # -- layout helpers ----------------------------------------------------------
    def fit(self, mob, w=None, h=None, move=True, grow=1.0):
        """Scale *mob* to fit the content area and centre it.

        By default it only shrinks. ``grow`` > 1 lets small components scale *up* (to at most that
        factor) so ready-made components, which are built compact, fill the frame.
        """
        w, h = w or self.area_w, h or self.area_h
        k = min(w / max(mob.width, 1e-6), h / max(mob.height, 1e-6), max(grow, 1.0))
        if abs(k - 1.0) > 1e-6:
            mob.scale(k)
        if move:
            mob.move_to(self.area_c)
        return mob

    def resolve_path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (self.base_dir / q)

    def _heading(self, text: str):
        t = Text(wrap(text, self.fw, 38, 0.9), font_size=38, weight=BOLD)
        self.fit(t, w=self.fw * 0.92, h=self.fh * 0.14, move=False)
        t.to_edge(UP, buff=self.fh * 0.035)
        return t

    def _caption(self, text: str):
        t = Text(wrap(text, self.fw, 26, 0.88), font_size=26, color=GREY_A, line_spacing=0.8)
        self.fit(t, w=self.fw * 0.92, h=self.fh * 0.17, move=False)
        t.to_edge(DOWN, buff=self.fh * 0.035)
        return t

    # -- main ---------------------------------------------------------------------
    def construct(self):
        self.camera.background_color = self.spec.get("background", "#1E1E2E")
        for i, d in enumerate(self.spec["scenes"]):
            self.run_block(i, d)

    def run_block(self, i: int, d: dict) -> None:
        bd = R.BLOCKS[d["type"]]
        p = R.filled(d)
        t0 = self.renderer.time
        self.chapters.append((t0, p.get("heading") or d.get("text") or d["type"].replace("_", " ").title()))
        if p.get("heading"):
            self.play(FadeIn(self._heading(p["heading"]), shift=DOWN * 0.2), run_time=0.4)
        narration = p.get("narration")
        if narration:
            self.play(FadeIn(self._caption(narration)), run_time=0.3)
        bd.run(self, p)
        need = (len(narration.split()) / (WORDS_PER_SECOND * self.pace)) if narration else 0.0
        wait = max(float(p.get("hold") or 0), need - (self.renderer.time - t0))
        if wait > 0.02:
            self.wait(wait)
        if narration:
            self.cues.append((t0, self.renderer.time, narration))
        if self.mobjects:
            self.play(FadeOut(*self.mobjects), run_time=0.4)


def render(spec: Union[dict, str, Path], out: Union[str, Path] = "llmanim_output",
           quality: str = "l", fmt: Optional[str] = None, latex: Optional[str] = None,
           only: Optional[int] = None, srt: bool = True) -> RenderResult:
    """
    Render a spec to ``<out>/<title>.mp4`` (+ ``.srt`` subtitles and ``.txt`` transcript).

    ``quality``  l|m|h|p|k  ·  ``fmt``  landscape|vertical|square (overrides the spec)
    ``latex``    auto|on|off  ·  ``only``  render just scene number *only* (fast iteration)
    """
    import llmanim
    import llmanim.spec  # noqa: F401  ensure blocks are registered

    base_dir = Path(spec).resolve().parent if isinstance(spec, (str, Path)) and \
        Path(str(spec)).suffix.lower() in {".json", ".yaml", ".yml"} else Path.cwd()
    spec = dict(load_spec(spec))
    errs = validate_spec(spec)
    if fmt:
        spec["format"] = fmt
    if not errs:
        errs = R.preflight(spec, base_dir)
    if errs:
        raise SpecError(errs)
    if quality not in QUALITY:
        raise SpecError([f"quality must be one of {sorted(QUALITY)}"])
    if only is not None:
        if not (0 <= only < len(spec["scenes"])):
            raise SpecError([f"--only {only} is out of range (0..{len(spec['scenes']) - 1})"])
        spec["scenes"] = [spec["scenes"][only]]
    if latex:
        llmanim.set_latex_mode(latex)

    short, fps = QUALITY[quality]
    layout = spec.get("format", "landscape")
    if layout == "vertical":
        pw, ph, fw, fh = short, int(round(short * 16 / 9 / 2) * 2), 8.0, 8.0 * 16 / 9
    elif layout == "square":
        pw, ph, fw, fh = short, short, 10.0, 10.0
    else:
        pw, ph, fw, fh = int(round(short * 16 / 9 / 2) * 2), short, 8.0 * 16 / 9, 8.0

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    slug = _slug(spec.get("title", "llmanim-video"))
    settings = {
        "media_dir": str(out / "_manim"), "pixel_width": pw, "pixel_height": ph,
        "frame_rate": fps, "frame_width": fw, "frame_height": fh, "output_file": slug,
        "verbosity": "ERROR", "progress_bar": "none", "disable_caching": True,
    }
    with tempconfig(settings):
        scene = SpecScene(spec, base_dir=base_dir)
        scene.render()
        produced = Path(scene.renderer.file_writer.movie_file_path)
        duration = float(scene.renderer.time)

    video = out / f"{slug}.mp4"
    shutil.copyfile(produced, video)
    shutil.rmtree(out / "_manim", ignore_errors=True)
    srt_path = tr_path = None
    if scene.cues and srt:
        srt_path = out / f"{slug}.srt"
        write_srt(scene.cues, srt_path)
        tr_path = out / f"{slug}.txt"
        tr_path.write_text("\n\n".join(t for _, _, t in scene.cues) + "\n", encoding="utf-8")
    ch_path = None
    if len(scene.chapters) >= 2 and srt:
        ch_path = out / f"{slug}.chapters.txt"
        write_chapters(scene.chapters, ch_path)
    return RenderResult(video, srt_path, tr_path, duration, scene.cues, ch_path)
