"""Small Manim drawing helpers shared by the scene blocks."""

from __future__ import annotations

import textwrap

import numpy as np
from manim import (BOLD, DOWN, GREY_A, GREY_B, GREY_C, LEFT, RIGHT, UP, WHITE, Axes, Line,
                   Rectangle, Text, VGroup, config)

from llmanim.stats.dist import best_step
from llmanim.styles.colors import (ATTENTION_COLOR, EMBEDDING_COLOR, FFN_COLOR, HIGHLIGHT_COLOR,
                                   NEGATIVE_COLOR, OUTPUT_COLOR, TOKEN_COLOR)

PALETTE = [EMBEDDING_COLOR, FFN_COLOR, TOKEN_COLOR, ATTENTION_COLOR, OUTPUT_COLOR,
           HIGHLIGHT_COLOR, "#00BCD4", "#E91E63"]


def txt(s, size=28, color=WHITE, bold=False, **kw):
    return Text(str(s), font_size=size, color=color, weight=BOLD if bold else "NORMAL", **kw)


def wrap(s: str, frame_w: float, size: int = 28, frac: float = 0.9) -> str:
    """Wrap text so a line fits roughly within *frac* of the frame width."""
    chars = max(12, int(frame_w * frac * (7.4 * 24 / size)))
    return "\n".join(textwrap.fill(line, chars) for line in str(s).split("\n"))


def make_axes(x_range, y_range, width, height, x_numbers=True, y_numbers=False,
              font=18, x_step=None, y_step=None, integer=False, label_min=None):
    """Axes with a clean look: x axis at the bottom (zero is labelled), and either no y axis
    (distributions) or a left-aligned y axis with 'nice' ticks."""
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    xs = x_step or best_step(x1 - x0, 9)
    if integer:  # discrete data: whole-number ticks only
        xs = max(1.0, float(round(xs)))
    ys = y_step or best_step(y1 - y0, 5)
    x0 = np.floor(x0 / xs + 1e-9) * xs   # snap to a tick so labels are tidy
    x1 = np.ceil(x1 / xs - 1e-9) * xs
    ax = Axes(
        x_range=[x0, x1, xs], y_range=[y0, y1, ys], x_length=width, y_length=height,
        tips=False,
        axis_config={"color": GREY_B, "stroke_width": 2},
        x_axis_config={"include_numbers": False},
        y_axis_config={"include_numbers": False, "include_ticks": False},
    )
    ax.y_axis.set_opacity(0)  # Manim puts it at x=0, through the middle of the plot
    if x_numbers:  # drawn by hand: Manim silently drops the label at 0
        labels = VGroup()
        t = x0
        while t <= x1 + 1e-9:
            val = t + 0.0  # avoid "-0"
            if label_min is not None and val < label_min - 1e-9:
                t += xs
                continue
            labels.add(Text(f"{val:.{_places(xs)}f}", font_size=font, color=WHITE)
                       .next_to(ax.x_axis.number_to_point(val), DOWN, buff=0.15))
            t += xs
        ax.add(labels)
    if y_numbers:
        extra = VGroup(Line(ax.c2p(x0, y0), ax.c2p(x0, y1), color=GREY_B, stroke_width=2))
        t = np.ceil(y0 / ys - 1e-9) * ys
        while t <= y1 + 1e-9:
            p0 = ax.c2p(x0, t)
            extra.add(Line(p0 + LEFT * 0.07, p0 + RIGHT * 0.07, color=GREY_B, stroke_width=2))
            extra.add(Text(f"{t + 0.0:.{_places(ys)}f}", font_size=font, color=WHITE).next_to(p0, LEFT, buff=0.15))
            t += ys
        ax.add(extra)
    return ax


def _places(step: float) -> int:
    if step >= 1:
        return 0 if abs(step - round(step)) < 1e-9 else 1
    return int(min(4, max(1, -np.floor(np.log10(step)) + (0 if step * 10 ** -np.floor(np.log10(step)) == 1 else 1))))


def bars(ax, xs, ys, width=0.8, color=EMBEDDING_COLOR, opacity=0.85):
    """Vertical bars centred on *xs* with heights *ys* in axes coordinates."""
    g = VGroup()
    base = ax.c2p(0, 0)[1]
    for x, y in zip(xs, ys):
        left, right = ax.c2p(x - width / 2, 0)[0], ax.c2p(x + width / 2, 0)[0]
        h = max(ax.c2p(0, y)[1] - base, 1e-3)
        r = Rectangle(width=max(right - left, 1e-3), height=h, stroke_width=0.8,
                      stroke_color=WHITE, fill_color=color, fill_opacity=opacity)
        r.move_to([(left + right) / 2, base + h / 2, 0])
        g.add(r)
    return g
