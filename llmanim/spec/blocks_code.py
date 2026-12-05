"""A syntax-highlighted code scene: reveal line by line, then spotlight ranges with notes."""

from __future__ import annotations

import re

from manim import (DOWN, LEFT, RIGHT, UP, Dot, FadeIn, LaggedStart, Rectangle, RoundedRectangle, Text,
                   VGroup)

from llmanim.spec.registry import Param as P
from llmanim.spec.registry import block, cross_check
from llmanim.spec.ui import txt
from llmanim.styles.colors import HIGHLIGHT_COLOR

MAX_LINES, MAX_COLS = 28, 100

# One theme, tuned for the dark background.
THEME = {
    "keyword": "#C792EA", "string": "#C3E88D", "number": "#F78C6C", "function": "#82AAFF",
    "class": "#FFCB6B", "builtin": "#89DDFF", "operator": "#89DDFF", "comment": "#6C7A89",
    "decorator": "#FFCB6B", "default": "#EEFFFF",
}


def _lexer(language: str):
    from pygments.lexers import get_lexer_by_name

    return get_lexer_by_name(language)


def _color(ttype) -> str:
    from pygments.token import Token

    if ttype in Token.Comment:
        return THEME["comment"]
    if ttype in Token.Name.Decorator:
        return THEME["decorator"]
    if ttype in Token.Keyword:
        return THEME["keyword"]
    if ttype in Token.Literal.String:
        return THEME["string"]
    if ttype in Token.Literal.Number:
        return THEME["number"]
    if ttype in Token.Name.Function:
        return THEME["function"]
    if ttype in Token.Name.Class:
        return THEME["class"]
    if ttype in Token.Name.Builtin:
        return THEME["builtin"]
    if ttype in Token.Operator:
        return THEME["operator"]
    return THEME["default"]


def tokenize_lines(code: str, language: str):
    """Split highlighted code into lines of (column, text, colour) runs. Pure function (testable)."""
    code = code.expandtabs(4).strip("\n")
    lines = [[] for _ in code.split("\n")]
    row = col = 0
    for ttype, value in _lexer(language).get_tokens(code):
        color = _color(ttype)
        for part_i, part in enumerate(value.split("\n")):
            if part_i > 0:
                row, col = row + 1, 0
            if row >= len(lines):
                break
            for m in re.finditer(r"\S+", part):
                lines[row].append((col + m.start(), m.group(), color))
            col += len(part)
    return lines


def _normalise_highlights(items, n_lines):
    out = []
    for it in items or []:
        if isinstance(it, int):
            out.append(((it, it), None))
        elif isinstance(it, list):
            out.append(((it[0], it[-1]), None))
        else:
            lines = it["lines"]
            lines = (lines, lines) if isinstance(lines, int) else (lines[0], lines[-1])
            out.append((lines, it.get("note")))
    return out


@block("code", "A syntax-highlighted code listing that appears line by line, then spotlights ranges of "
       "lines with a note under each. Any language Pygments knows (python, javascript, bash, c, rust ...).",
       [P("code", "str", doc="The source code (up to 28 lines of up to 100 characters)."),
        P("language", "str", "python", "Language for highlighting."),
        P("highlight", "any", None, "Lines to spotlight one after another: a line number, [first, last], or "
          "{lines: [first, last], note: 'text'}. Line numbers start at 1."),
        P("line_numbers", "bool", True, "Show line numbers."),
        P("filename", "str", None, "Optional title shown above the code, e.g. attention.py.")],
       {"type": "code", "heading": "Scaled dot-product attention", "language": "python", "filename": "attention.py",
        "code": "def attention(q, k, v):\n    d = q.shape[-1]\n    scores = q @ k.T / d ** 0.5\n    weights = softmax(scores, dim=-1)\n    return weights @ v",
        "highlight": [{"lines": [3, 3], "note": "compare every query with every key"},
                      {"lines": [4, 4], "note": "turn scores into weights that sum to 1"},
                      {"lines": [5, 5], "note": "mix the values using those weights"}]}, "code")
def code(s, p):
    mono = _mono_font()
    fs = 22
    kw = {"font": mono} if mono else {}
    cw = Text("M" * 20, font_size=fs, **kw).width / 20
    toks = tokenize_lines(p["code"], p["language"])
    n = len(toks)
    src_lines = p["code"].expandtabs(4).strip("\n").split("\n")
    gutter = (len(str(n)) + 2) * cw if p["line_numbers"] else 0.0

    # One Pango layout for the whole listing: every token shares a baseline and a character grid.
    # (Placing tokens as separate Text objects centres each by its own bounding box, so letters
    # with different heights end up at different heights.)
    block_txt = Text("\n".join(src_lines), font_size=fs, line_spacing=0.9, disable_ligatures=True, **kw)
    glyphs = list(block_txt.submobjects)
    # Manim keeps one glyph slot per *character*, spaces and newlines included (spaces/newlines are empty).
    if len(glyphs) != sum(len(l) for l in src_lines) + len(src_lines) - 1:
        raise RuntimeError(f"code layout mismatch ({len(glyphs)} glyph slots for {len(src_lines)} lines)")
    rows = VGroup()
    gi = 0
    for line_src, runs in zip(src_lines, toks):
        color_at = {col + j: color for col, text, color in runs for j in range(len(text))}
        line = VGroup()
        for c in range(len(line_src)):
            if c in color_at:
                glyphs[gi].set_color(color_at[c])
                line.add(glyphs[gi])
            gi += 1
        gi += 1                                           # the newline
        rows.add(line)
    # vertical position of each line: linear in the line index (blank lines have no glyphs to measure)
    ref = Text("H\nH", font_size=fs, line_spacing=0.9, **kw)
    lh = ref[0].get_center()[1] - ref[1].get_center()[1]
    first = next(k for k, r in enumerate(rows) if len(r))
    y_first = float(sorted(g.get_center()[1] for g in rows[first])[len(rows[first]) // 2])
    ys = [y_first - (k - first) * lh for k in range(n)]
    indent = min((len(l) - len(l.lstrip()) for l in src_lines if l.strip()), default=0)
    block_txt.shift(RIGHT * (gutter + indent * cw - block_txt.get_left()[0]))
    nums = VGroup()
    if p["line_numbers"]:
        for k in range(n):
            num = Text(str(k + 1), font_size=fs - 3, color="#4B5263", **kw)
            num.move_to([len(str(n)) * cw - num.width / 2, ys[k], 0])
            nums.add(num)
    # invisible per-line anchors: they scale and move with the listing, so highlight bands stay aligned
    anchors = VGroup(*[Dot([0, y, 0], radius=0.001).set_opacity(0) for y in ys])
    body = VGroup(nums, block_txt, anchors)
    pad = cw * 1.6
    bg = RoundedRectangle(corner_radius=0.18, width=body.width + 2 * pad, height=body.height + 2 * pad * 0.85,
                          fill_color="#12121C", fill_opacity=1, stroke_color="#33334A", stroke_width=2)
    bg.move_to(body)
    group = VGroup(bg, body)
    title = None
    if p["filename"]:
        title = txt(p["filename"], 22, color="#8A93A6").next_to(bg, UP, buff=0.15).align_to(bg, LEFT)
        group.add(title)
    hl = _normalise_highlights(p["highlight"], n)
    note_h = 0.7 if any(note for _, note in hl) else 0.0
    group.shift(UP * note_h / 2)
    # fit: leave room for the note line
    area_h = s.area_h - note_h
    k = min(s.area_w / group.width, area_h / group.height, 1.7)
    group.scale(k)
    group.move_to(s.area_c + UP * note_h / 2)

    s.play(FadeIn(bg), *([FadeIn(title)] if title else []), run_time=0.5)
    reveal = [FadeIn(VGroup(nums[i] if p["line_numbers"] else VGroup(), rows[i]), shift=RIGHT * 0.12) for i in range(n)]
    s.play(LaggedStart(*reveal, lag_ratio=0.18), run_time=min(3.0, 0.14 * n + 0.6))
    if not hl:
        return
    s.wait(0.4)
    note_mob = None
    for (a, b), note in hl:
        a, b = max(1, a), min(n, b)
        ay = [m.get_center()[1] for m in anchors]
        lh_s = (ay[0] - ay[-1]) / (n - 1) if n > 1 else lh * k
        top_y, bot_y = ay[a - 1] + lh_s * 0.55, ay[b - 1] - lh_s * 0.55
        band = Rectangle(width=bg.width * 0.97, height=abs(top_y - bot_y),
                         fill_color=HIGHLIGHT_COLOR, fill_opacity=0.14, stroke_width=0)
        band.move_to([bg.get_center()[0], (top_y + bot_y) / 2, 0])
        dim = [r.animate.set_opacity(0.3) for i, r in enumerate(rows) if not a - 1 <= i <= b - 1]
        dimn = [m.animate.set_opacity(0.3) for i, m in enumerate(nums) if not a - 1 <= i <= b - 1] if p["line_numbers"] else []
        undim = [r.animate.set_opacity(1) for i, r in enumerate(rows) if a - 1 <= i <= b - 1]
        anims = [FadeIn(band), *dim, *dimn, *undim]
        new_note = txt(note, 28, color=HIGHLIGHT_COLOR).next_to(bg, DOWN, buff=0.3) if note else None
        if new_note is not None:
            if new_note.width > s.area_w:
                new_note.scale_to_fit_width(s.area_w)
            anims.append(FadeIn(new_note, shift=UP * 0.1))
        if note_mob is not None:
            anims.append(note_mob.animate.set_opacity(0))
        s.play(*anims, run_time=0.6)
        s.wait(0.9)
        s.play(band.animate.set_opacity(0), run_time=0.2)
        s.remove(band)
        note_mob = new_note if new_note is not None else note_mob
    s.play(*[r.animate.set_opacity(1) for r in rows], *([m.animate.set_opacity(1) for m in nums] if p["line_numbers"] else []),
           *([note_mob.animate.set_opacity(0)] if note_mob is not None else []), run_time=0.5)


def _mono_font() -> str:
    from llmanim.styles.fonts import FONTS

    return FONTS.MONO


@cross_check("code")
def _code_check(d):
    errs = []
    src = d["code"].expandtabs(4).strip("\n")
    lines = src.split("\n")
    if not src.strip():
        return ["'code' is empty"]
    if len(lines) > MAX_LINES:
        errs.append(f"'code' has {len(lines)} lines; the maximum is {MAX_LINES} (split it across scenes)")
    too_long = [i + 1 for i, ln in enumerate(lines) if len(ln) > MAX_COLS]
    if too_long:
        errs.append(f"line(s) {too_long[:5]} are longer than {MAX_COLS} characters; wrap them")
    try:
        _lexer(d["language"])
    except Exception:  # noqa: BLE001
        errs.append(f"unknown language {d['language']!r} (try python, javascript, bash, c, cpp, rust, go, json, yaml, sql)")
    for i, it in enumerate(d.get("highlight") or []):
        try:
            (a, b), note = _normalise_highlights([it], len(lines))[0]
            if not (isinstance(a, int) and isinstance(b, int)) or not 1 <= a <= b <= len(lines):
                errs.append(f"highlight[{i}] lines must satisfy 1 <= first <= last <= {len(lines)}")
            if note is not None and not isinstance(note, str):
                errs.append(f"highlight[{i}] note must be text")
        except Exception:  # noqa: BLE001
            errs.append(f"highlight[{i}] must be a line number, [first, last], or {{lines: [first, last], note: text}}")
    return errs
