"""Scenes for the parts of the LLM story the component library does not cover:
pipelines (RAG / RLHF / agent loops), LoRA, quantization, scaling laws, gradient descent."""

from __future__ import annotations

import textwrap

import numpy as np
from manim import (DOWN, GREY_B, GREY_C, LEFT, PI, RIGHT, UP, WHITE, Arrow, Create, CurvedArrow,
                   Dot, FadeIn, GrowArrow, Indicate, Line, LaggedStart, Rectangle, RoundedRectangle,
                   Transform, VGroup, VMobject, Write)

from llmanim.spec.registry import Param as P
from llmanim.spec.registry import block, cross_check
from llmanim.spec.ui import PALETTE, make_axes, txt
from llmanim.styles.colors import (ATTENTION_COLOR, EMBEDDING_COLOR, FFN_COLOR, HIGHLIGHT_COLOR,
                                   NEGATIVE_COLOR, OUTPUT_COLOR, TOKEN_COLOR)


# ═══════════════════════════ pipeline ═════════════════════════════════════════
@block("pipeline", "A left-to-right flow of steps with arrows, an optional feedback loop, and a pulse that "
       "travels through it. Use it for RAG, RLHF, agent loops, training pipelines, anything with stages.",
       [P("steps", "list[str]", doc="Step names (2-7)."),
        P("details", "list[str]", None, "A short line of detail under each step."),
        P("loop", "bool", False, "Draw an arrow from the last step back to the first."),
        P("loop_label", "str", None, "Label for the loop arrow, e.g. 'repeat'.")],
       {"type": "pipeline", "heading": "Retrieval-augmented generation",
        "steps": ["Question", "Embed", "Vector search", "Top-k chunks", "LLM", "Answer"],
        "details": ["user query", "to a vector", "nearest neighbours", "added to prompt", "reads context", "grounded reply"]},
       "llm")
def pipeline(s, p):
    steps, n = p["steps"], len(p["steps"])
    box_w, box_h, gap = 2.3, 1.05, 0.75
    boxes, arrows, notes = VGroup(), VGroup(), VGroup()
    for i, name in enumerate(steps):
        col = PALETTE[i % len(PALETTE)]
        r = RoundedRectangle(width=box_w, height=box_h, corner_radius=0.15, stroke_color=col, stroke_width=3,
                             fill_color=col, fill_opacity=0.18)
        t = txt(textwrap.fill(name, 13), 24, color=WHITE, bold=True)
        if t.width > box_w * 0.88:
            t.scale_to_fit_width(box_w * 0.88)
        boxes.add(VGroup(r, t.move_to(r)))
    boxes.arrange(RIGHT, buff=gap)
    for i in range(n - 1):
        arrows.add(Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.08, stroke_width=4,
                         max_tip_length_to_length_ratio=0.35, color=GREY_B))
    if p["details"]:
        for i, d in enumerate(p["details"]):
            t = txt(textwrap.fill(d, 16), 18, color=GREY_B)
            if t.width > box_w * 1.05:
                t.scale_to_fit_width(box_w * 1.05)
            notes.add(t.next_to(boxes[i], DOWN, buff=0.2))
    loop_arrow = loop_lbl = None
    if p["loop"]:
        loop_arrow = CurvedArrow(boxes[-1].get_bottom() + DOWN * (0.55 if p["details"] else 0.05),
                                 boxes[0].get_bottom() + DOWN * (0.55 if p["details"] else 0.05),
                                 angle=-PI / 2.6, color=HIGHLIGHT_COLOR, stroke_width=4)
        if p["loop_label"]:
            loop_lbl = txt(p["loop_label"], 22, color=HIGHLIGHT_COLOR).next_to(loop_arrow, DOWN, buff=0.15)
    whole = VGroup(boxes, arrows, notes, *[m for m in (loop_arrow, loop_lbl) if m is not None])
    s.fit(whole)
    for i in range(n):
        anims = [FadeIn(boxes[i], shift=UP * 0.2)]
        if i > 0:
            anims.append(GrowArrow(arrows[i - 1]))
        if p["details"]:
            anims.append(FadeIn(notes[i]))
        s.play(*anims, run_time=0.55)
    if loop_arrow is not None:
        s.play(Create(loop_arrow), *( [FadeIn(loop_lbl)] if loop_lbl else []), run_time=0.8)
    for i in range(n):
        s.play(Indicate(boxes[i], color=HIGHLIGHT_COLOR, scale_factor=1.08), run_time=0.45)


@cross_check("pipeline")
def _pipe_check(d):
    errs = []
    if not 2 <= len(d["steps"]) <= 7:
        errs.append("use between 2 and 7 steps")
    if d.get("details") and len(d["details"]) != len(d["steps"]):
        errs.append(f"'details' has {len(d['details'])} entries but 'steps' has {len(d['steps'])}")
    return errs


# ═══════════════════════════ lora ═════════════════════════════════════════════
@block("lora", "LoRA fine-tuning: instead of updating a huge weight matrix W, learn two thin matrices B and A "
       "whose product is the update. Shows the matrices to scale and the parameter saving.",
       [P("d_in", "int", 4096, "Input width of the weight matrix.", min=16, max=1000000),
        P("d_out", "int", 4096, "Output width of the weight matrix.", min=16, max=1000000),
        P("rank", "int", 8, "LoRA rank r.", min=1, max=1024)],
       {"type": "lora", "heading": "LoRA: train 0.4% of the weights", "d_in": 4096, "d_out": 4096, "rank": 8}, "llm")
def lora(s, p):
    d_in, d_out, r = p["d_in"], p["d_out"], p["rank"]
    side = 3.0
    h_w, w_w = side * min(d_out / max(d_in, d_out), 1), side * min(d_in / max(d_in, d_out), 1)
    thin = max(0.28, side * r / max(d_in, d_out))

    def mat(w, h, col, label, sub):
        rect = Rectangle(width=w, height=h, stroke_color=col, stroke_width=3, fill_color=col, fill_opacity=0.28)
        lab = txt(label, 34, color=col, bold=True).next_to(rect, UP, buff=0.18)
        sb = txt(sub, 20, color=GREY_B).next_to(rect, DOWN, buff=0.18)
        return VGroup(rect, lab, sb)

    W = mat(w_w, h_w, GREY_C, "W", f"{d_out:,} × {d_in:,}  (frozen)")
    B = mat(thin, h_w, OUTPUT_COLOR, "B", f"{d_out:,} × {r}")
    A = mat(w_w, thin, TOKEN_COLOR, "A", f"{r} × {d_in:,}")
    plus, times = txt("+", 56), txt("×", 44)
    row = VGroup(W, plus, B, times, A).arrange(RIGHT, buff=0.45, aligned_edge=DOWN)
    full, lora_p = d_in * d_out, r * (d_in + d_out)
    pct = 100 * lora_p / full
    stats = VGroup(
        txt(f"full fine-tune: {full:,} parameters", 28, color=GREY_B),
        txt(f"LoRA: {lora_p:,} parameters  ({pct:.2f}% of W)", 30, color=HIGHLIGHT_COLOR, bold=True),
        txt("W′ = W + B·A", 32, color=WHITE),
    ).arrange(DOWN, buff=0.25)
    whole = VGroup(row, stats).arrange(DOWN, buff=0.7)
    s.fit(whole)
    s.play(FadeIn(W, shift=UP * 0.2), run_time=0.8)
    s.play(FadeIn(plus), FadeIn(B, shift=UP * 0.2), FadeIn(times), FadeIn(A, shift=UP * 0.2), run_time=1.2)
    s.play(FadeIn(stats[0]), run_time=0.5)
    s.play(FadeIn(stats[1], shift=UP * 0.15), run_time=0.6)
    s.play(Write(stats[2]), run_time=0.8)


@cross_check("lora")
def _lora_check(d):
    return [f"'rank' ({d['rank']}) should be smaller than min(d_in, d_out) = {min(d['d_in'], d['d_out'])}"] \
        if d["rank"] >= min(d["d_in"], d["d_out"]) else []


# ═══════════════════════════ quantization ═════════════════════════════════════
@block("quantization", "Quantization: real-valued weights snap to a small grid of levels. Shows the rounding "
       "error for each bit width, then the memory a model needs at each precision.",
       [P("bits", "list[int]", [8, 4, 3], "Bit widths to step through (2-8).", min=1),
        P("params_billion", "num", 7, "Model size in billions of parameters, for the memory bars.", min=0.01, max=2000),
        P("seed", "int", 1, "Seed for the sample weights.")],
       {"type": "quantization", "heading": "Quantization", "bits": [8, 4, 3], "params_billion": 7}, "llm")
def quantization(s, p):
    rng = np.random.default_rng(p["seed"])
    vals = np.sort(rng.normal(0, 1, 14))
    lo, hi = float(vals.min()) - 0.1, float(vals.max()) + 0.1
    W = s.area_w * 0.88
    x = lambda v: (v - lo) / (hi - lo) * W - W / 2          # noqa: E731
    base_y = 0.9
    axis = Line([-W / 2, base_y, 0], [W / 2, base_y, 0], color=GREY_B, stroke_width=2)
    orig = VGroup(*[Dot([x(v), base_y, 0], radius=0.09, color=EMBEDDING_COLOR) for v in vals])
    group = VGroup(axis, orig)
    cap0 = txt("original weights (32-bit floats)", 26, color=EMBEDDING_COLOR).move_to([0, base_y + 1.05, 0])

    def snapped(b):
        levels = 2 ** b
        step = (hi - lo) / (levels - 1)
        q = lo + np.round((vals - lo) / step) * step
        ticks = VGroup()
        if levels <= 64:
            for t in np.linspace(lo, hi, levels):
                ticks.add(Line([x(t), base_y - 0.18, 0], [x(t), base_y - 0.02, 0], color=FFN_COLOR, stroke_width=2))
        dots = VGroup(*[Dot([x(v), base_y - 0.55, 0], radius=0.09, color=FFN_COLOR) for v in q])
        errs = VGroup(*[Line([x(v), base_y, 0], [x(qv), base_y - 0.55, 0], color=NEGATIVE_COLOR, stroke_width=1.6)
                        for v, qv in zip(vals, q)])
        cap = txt(f"{b}-bit: {levels} levels   max error {np.abs(q - vals).max():.3f}", 26, color=FFN_COLOR)
        return ticks, dots, errs, cap.move_to([0, base_y + 1.05, 0])

    # memory bars
    gb = lambda bits: p["params_billion"] * bits / 8                # noqa: E731
    mem = [("FP32", 32, GREY_C), ("FP16", 16, EMBEDDING_COLOR), ("INT8", 8, TOKEN_COLOR), ("INT4", 4, HIGHLIGHT_COLOR)]
    scale = (s.area_w * 0.5) / gb(32)
    mem_g = VGroup()
    for i, (name, bits, col) in enumerate(mem):
        bar = Rectangle(width=max(gb(bits) * scale, 0.04), height=0.36, stroke_width=0, fill_color=col, fill_opacity=0.9)
        bar.move_to([-W / 2 + 1.0 + bar.width / 2, -1.4 - i * 0.55, 0])
        nm = txt(name, 22).next_to(bar, LEFT, buff=0.2)
        val = txt(f"{gb(bits):,.1f} GB", 22, color=GREY_B).next_to(bar, RIGHT, buff=0.15)
        mem_g.add(VGroup(bar, nm, val))
    title_mem = txt(f"memory for a {p['params_billion']:g}B-parameter model", 24, color=GREY_B).move_to([0, -0.95, 0])
    whole = VGroup(group, cap0, mem_g, title_mem)
    k = min(1.0, s.area_w / whole.width, s.area_h / whole.height)
    off = s.area_c - whole.get_center()

    def place(m):
        m.scale(k, about_point=whole.get_center()).shift(off)
        return m

    objs = [axis, orig, cap0, title_mem, mem_g]
    shown = [place(o) for o in objs]
    s.play(Create(axis), FadeIn(orig), FadeIn(cap0), run_time=1.0)
    cur = None
    for b in p["bits"]:
        ticks, dots, errs, cap = (place(m) for m in snapped(b))
        if cur is None:
            s.play(FadeIn(ticks), FadeIn(dots), FadeIn(errs), Transform(cap0, cap), run_time=1.2)
            cur = (ticks, dots, errs)
        else:
            s.play(Transform(cur[0], ticks), Transform(cur[1], dots), Transform(cur[2], errs), Transform(cap0, cap), run_time=1.2)
        s.wait(0.5)
    s.play(FadeIn(title_mem), LaggedStart(*[FadeIn(g, shift=RIGHT * 0.2) for g in mem_g], lag_ratio=0.2), run_time=1.4)


@cross_check("quantization")
def _quant_check(d):
    return ["each entry of 'bits' must be between 2 and 8"] if any(b < 2 or b > 8 for b in d["bits"]) or not d["bits"] else []


# ═══════════════════════════ scaling law ══════════════════════════════════════
@block("scaling_law", "Scaling laws: test loss falls as a straight line on log-log axes as compute (or data, or "
       "parameters) grows. Use your own measurements, or generate a clean synthetic curve.",
       [P("points", "any", None, "Optional list of [x, y] measurements (both positive)."),
        P("exponent", "num", 0.05, "For generated data: loss ~ x^-exponent.", min=0.005, max=1),
        P("x_label", "str", "compute (FLOPs)", "X axis label."),
        P("y_label", "str", "test loss", "Y axis label."),
        P("x_range", "list[num]", [1e18, 1e24], "For generated data: smallest and largest x."),
        P("seed", "int", 2, "Noise seed for generated data.")],
       {"type": "scaling_law", "heading": "Scaling laws", "exponent": 0.05}, "llm")
def scaling_law(s, p):
    if p["points"]:
        pts = np.asarray(p["points"], dtype=float)
    else:
        rng = np.random.default_rng(p["seed"])
        xs = np.logspace(np.log10(p["x_range"][0]), np.log10(p["x_range"][1]), 9)
        ys = 4.2 * (xs / xs[0]) ** (-p["exponent"]) * np.exp(rng.normal(0, 0.012, len(xs)))
        pts = np.column_stack([xs, ys])
    lx, ly = np.log10(pts[:, 0]), np.log10(pts[:, 1])
    slope, icpt = np.polyfit(lx, ly, 1)
    xl0, xl1 = np.floor(lx.min()), np.ceil(lx.max())
    yl0, yl1 = np.floor(ly.min() * 10) / 10 - 0.05, np.ceil(ly.max() * 10) / 10 + 0.05
    ax = make_axes([xl0, xl1], [yl0, yl1], s.area_w * 0.82, s.area_h * 0.62, x_numbers=False, y_numbers=False,
                   x_step=1, y_step=0.1)
    ax.move_to(s.area_c + DOWN * s.area_h * 0.06)
    labels = VGroup()
    for k in np.arange(xl0, xl1 + 1e-9, max(1, round((xl1 - xl0) / 6))):
        labels.add(txt(f"10^{int(k)}", 18).next_to(ax.x_axis.number_to_point(k), DOWN, buff=0.15))
    for v in np.linspace(yl0, yl1, 5):
        labels.add(txt(f"{10 ** v:.2f}", 18).next_to(ax.c2p(xl0, v), LEFT, buff=0.15))
    left = ax.c2p(xl0, yl0)[0]
    labels.add(txt(p["x_label"], 22, color=GREY_B).next_to(ax.x_axis, DOWN, buff=0.6))
    labels.add(txt(p["y_label"], 22, color=GREY_B).next_to(ax.get_corner(UP + LEFT), UP, buff=0.42).align_to(ax, LEFT))
    dots = VGroup(*[Dot(ax.c2p(a, b), radius=0.08, color=EMBEDDING_COLOR) for a, b in zip(lx, ly)])
    line = Line(ax.c2p(xl0, slope * xl0 + icpt), ax.c2p(xl1, slope * xl1 + icpt), color=HIGHLIGHT_COLOR, stroke_width=4)
    gain = (1 - 10 ** slope) * 100
    note = txt(f"each 10× → loss × {10 ** slope:.2f}  ({gain:.0f}% lower)", 28, color=HIGHLIGHT_COLOR).next_to(ax, UP, buff=0.3)
    s.play(Create(ax), FadeIn(labels), run_time=0.9)
    s.play(LaggedStart(*[FadeIn(d, scale=1.6) for d in dots], lag_ratio=0.18), run_time=1.8)
    s.play(Create(line), run_time=1.0)
    s.play(FadeIn(note, shift=UP * 0.15), run_time=0.6)


@cross_check("scaling_law")
def _scale_check(d):
    errs = []
    if d.get("points") is not None:
        from llmanim.spec.registry import check_kind
        e = check_kind("matrix", d["points"])
        if e:
            errs.append(f"'points' {e}")
        elif len(d["points"][0]) != 2 or len(d["points"]) < 3:
            errs.append("'points' needs at least 3 rows of [x, y]")
        elif any(v <= 0 for row in d["points"] for v in row):
            errs.append("'points' values must be positive (log axes)")
    xr = d.get("x_range", [1e18, 1e24])
    if len(xr) != 2 or not 0 < xr[0] < xr[1]:
        errs.append("'x_range' must be [smallest, largest] with 0 < smallest < largest")
    return errs


# ═══════════════════════════ gradient descent ═════════════════════════════════
@block("gradient_descent", "Gradient descent on a loss curve: the same start with different learning rates, so "
       "you can see too small (slow), about right, and too large (diverges).",
       [P("learning_rates", "list[num]", [0.05, 0.4, 1.05], "Learning rates to try, one after another (1-4)."),
        P("steps", "int", 10, "Update steps per run.", min=2, max=40),
        P("start", "num", 2.5, "Starting x position.", min=-3, max=3),
        P("function", "str", "bowl", "Shape of the loss curve.", choices=("bowl", "bumpy"))],
       {"type": "gradient_descent", "heading": "The learning rate matters"}, "llm")
def gradient_descent(s, p):
    f, g = ((lambda x: x * x, lambda x: 2 * x) if p["function"] == "bowl"
            else (lambda x: x * x + 1.2 * np.sin(3 * x), lambda x: 2 * x + 3.6 * np.cos(3 * x)))
    xs = np.linspace(-3, 3, 240)
    ymax = float(max(f(xs)) * 1.05)
    ymin = float(min(f(xs))) - 0.2
    ax = make_axes([-3, 3], [ymin, ymax], s.area_w * 0.8, s.area_h * 0.66, y_numbers=False)
    ax.move_to(s.area_c + DOWN * s.area_h * 0.07)
    curve = ax.plot(lambda x: f(x), x_range=[-3, 3, 0.03], color=EMBEDDING_COLOR, stroke_width=5, use_smoothing=False)
    s.play(Create(ax), Create(curve), run_time=1.2)
    lab_x = txt("weight", 20, color=GREY_B).next_to(ax.x_axis, DOWN, buff=0.55)
    lab_y = txt("loss", 20, color=GREY_B).next_to(ax.get_corner(UP + LEFT), UP, buff=0.1).align_to(ax, LEFT)
    s.play(FadeIn(lab_x), FadeIn(lab_y), run_time=0.4)
    for k, lr in enumerate(p["learning_rates"]):
        col = [TOKEN_COLOR, HIGHLIGHT_COLOR, OUTPUT_COLOR, ATTENTION_COLOR][k % 4]
        w = float(p["start"])
        path = [w]
        for _ in range(p["steps"]):
            w = w - lr * g(w)
            path.append(w)
            if not np.isfinite(w) or abs(w) > 3.4:
                break
        diverged = (not np.isfinite(path[-1])) or abs(path[-1]) > 3.4
        inside = [v for v in path if abs(v) <= 3.0]
        dot = Dot(ax.c2p(inside[0], f(inside[0])), radius=0.13, color=col)
        title = txt(f"learning rate = {lr:g}", 28, color=col, bold=True).next_to(ax, UP, buff=0.3)
        s.play(FadeIn(dot, scale=1.5), FadeIn(title), run_time=0.5)
        trail = VGroup()
        for a, b in zip(inside, inside[1:]):
            seg = Line(ax.c2p(a, f(a)), ax.c2p(b, f(b)), color=col, stroke_width=2.5)
            trail.add(seg)
            s.play(dot.animate.move_to(ax.c2p(b, f(b))), Create(seg), run_time=max(0.12, 1.6 / max(len(inside), 1)))
        verdict = ("diverges!  the steps overshoot" if diverged
                   else f"final loss {f(path[-1]):.3f}" + ("  (still far from the minimum)" if abs(path[-1]) > 0.6 and p["function"] == "bowl" else ""))
        out = txt(verdict, 26, color=NEGATIVE_COLOR if diverged else col).next_to(ax, DOWN, buff=0.95)
        s.play(FadeIn(out, shift=UP * 0.1), run_time=0.4)
        s.wait(0.6)
        s.play(FadeOut_all(dot, trail, title, out), run_time=0.4)


def FadeOut_all(*mobs):  # noqa: N802
    from manim import FadeOut
    return FadeOut(*mobs)


@cross_check("gradient_descent")
def _gd_check(d):
    errs = []
    if not 1 <= len(d["learning_rates"]) <= 4:
        errs.append("use between 1 and 4 learning rates")
    if any(lr <= 0 or lr > 5 for lr in d["learning_rates"]):
        errs.append("learning rates must be between 0 and 5")
    return errs
