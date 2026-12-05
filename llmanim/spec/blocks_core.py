"""Core scene blocks: text, equations, tokens, attention, charts, sampling."""

from __future__ import annotations

import numpy as np
from manim import (BOLD, PI, DOWN, GREY_B, GREY_C, LEFT, RIGHT, UP, UR, UL, WHITE, Create, FadeIn,
                   LaggedStart, Line, MathTex, ReplacementTransform, Rectangle,
                   SurroundingRectangle, Text, Transform, VGroup, VMobject, Write)

from llmanim.base.utils import (lerp_color, make_attention_weights, softmax, top_k_filter,
                                top_p_filter)
from llmanim.spec.registry import Param as P
from llmanim.spec.registry import block, cross_check, preflight_check
from llmanim.spec.ui import PALETTE, bars, make_axes, txt, wrap
from llmanim.styles.colors import ATTENTION_COLOR, HIGHLIGHT_COLOR, OUTPUT_COLOR, TOKEN_COLOR
from llmanim.tokenization.token_box import TokenRow


# ─────────────────────────────── text ─────────────────────────────────────────
@block("title", "A title card with an optional subtitle.",
       [P("text", "str", doc="Main title."), P("subtitle", "str", None, "Smaller line below.")],
       {"type": "title", "text": "How Attention Works", "subtitle": "A visual guide"})
def title(s, p):
    t = txt(wrap(p["text"], s.fw, 56, 0.85), 56, bold=True)
    g = VGroup(t)
    if p["subtitle"]:
        g.add(txt(wrap(p["subtitle"], s.fw, 28, 0.85), 28, color=GREY_B))
    g.arrange(DOWN, buff=0.4)
    s.fit(g)
    s.play(Write(t), run_time=1.2)
    if p["subtitle"]:
        s.play(FadeIn(g[1], shift=UP * 0.2), run_time=0.6)


@block("text", "One statement, shown large. Good for a key takeaway.",
       [P("text", "str", doc="The statement."), P("size", "int", 40, "Font size.", min=12, max=96),
        P("color", "str", "#FFFFFF", "Text colour (hex).")],
       {"type": "text", "text": "Attention lets every token look at every other token."})
def text_block(s, p):
    t = txt(wrap(p["text"], s.fw, p["size"], 0.85), p["size"], color=p["color"])
    s.fit(t)
    s.play(FadeIn(t, shift=UP * 0.2), run_time=0.8)


@block("bullets", "A list of points revealed one at a time.",
       [P("items", "list[str]", doc="The bullet points (2-7 works best).")],
       {"type": "bullets", "heading": "Why it matters",
        "items": ["Captures long-range context", "Runs in parallel", "Scales with data"]})
def bullets(s, p):
    rows = VGroup(*[txt("•  " + wrap(i, s.fw, 32, 0.8), 32) for i in p["items"]])
    rows.arrange(DOWN, aligned_edge=LEFT, buff=0.45)
    s.fit(rows)
    for r in rows:
        s.play(FadeIn(r, shift=RIGHT * 0.3), run_time=0.5)
        s.wait(0.3)


@block("equation", "A formula, or a sequence of formulas that morph into one another.",
       [P("latex", "str", None, "A LaTeX formula."),
        P("steps", "list[str]", None, "Several formulas shown in turn (use instead of latex)."),
        P("color", "str", "#FFFFFF", "Colour (hex).")],
       {"type": "equation", "latex": "\\text{softmax}(x_i)=\\frac{e^{x_i}}{\\sum_j e^{x_j}}"})
def equation(s, p):
    forms = p["steps"] or [p["latex"]]
    mobs = [MathTex(f, font_size=64, color=p["color"]) for f in forms]
    k = min(1.0, *[min(s.area_w / m.width, s.area_h / m.height) for m in mobs])
    for m in mobs:
        m.scale(k).move_to(s.area_c)
    s.play(Write(mobs[0]), run_time=1.2)
    for a, b in zip(mobs, mobs[1:]):
        s.wait(0.8)
        s.play(ReplacementTransform(a, b), run_time=1.0)


@cross_check("equation")
def _eq_check(d):
    return [] if (d.get("latex") or d.get("steps")) else ["give either 'latex' or 'steps'"]


# ─────────────────────────────── tokens ───────────────────────────────────────
@block("tokens", "A row of token boxes, optionally highlighting some one after another.",
       [P("tokens", "list[str]", doc="The tokens to show."),
        P("ids", "list[int]", None, "Token ids (defaults to made-up ids)."),
        P("highlight", "list[int]", [], "Indices to highlight in sequence.")],
       {"type": "tokens", "tokens": ["The", "cat", "sat", "down"], "highlight": [1]}, "llm")
def tokens(s, p):
    row = TokenRow(p["tokens"], token_ids=p["ids"])
    s.fit(row)
    s.play(row.appear())
    for i in p["highlight"]:
        s.play(row.highlight_token(i), run_time=0.5)


@cross_check("tokens")
def _tok_check(d):
    n, errs = len(d["tokens"]), []
    if d.get("ids") and len(d["ids"]) != n:
        errs.append(f"'ids' has {len(d['ids'])} values but 'tokens' has {n}")
    for i in d.get("highlight") or []:
        if not 0 <= i < n:
            errs.append(f"'highlight' index {i} is out of range (0..{n - 1})")
    if n > 24:
        errs.append("too many tokens to display legibly (max 24)")
    return errs


# ─────────────────────────────── attention ────────────────────────────────────
@block("attention", "An attention heatmap (rows = queries, columns = keys) that reveals row by row, "
       "then calls out what one token attends to. Use your own weights, auto-generated demo "
       "weights, or real ones from a Hugging Face model (model + text).",
       [P("tokens", "list[str]", None, "Tokens (optional if 'model' and 'text' are given)."),
        P("weights", "any", "auto", "'auto' or a square matrix of attention weights."),
        P("query", "int", None, "Row to highlight (default: the last token)."),
        P("causal", "bool", True, "For 'auto' weights: mask future tokens."),
        P("seed", "int", 0, "Seed for 'auto' weights."),
        P("model", "str", None, "Hugging Face model id; needs `pip install llmanim[hf]`."),
        P("text", "str", None, "Text to run through 'model'."),
        P("layer", "int", -1, "Layer to read from 'model'."),
        P("head", "any", "mean", "Head index, or 'mean' to average heads.")],
       {"type": "attention", "heading": "Who does 'it' look at?",
        "tokens": ["the", "animal", "didn't", "cross", "it"],
        "weights": [[1, 0, 0, 0, 0], [0.3, 0.7, 0, 0, 0], [0.1, 0.5, 0.4, 0, 0],
                    [0.1, 0.3, 0.2, 0.4, 0], [0.05, 0.8, 0.05, 0.02, 0.08]], "query": 4}, "llm")
def attention(s, p):
    toks, W = _attention_data(p)
    n = len(toks)
    cell = min(0.95, 5.6 / n)
    fs = int(np.clip(cell * 30, 10, 24))
    vmax = float(W.max()) or 1.0
    grid, cells = VGroup(), []
    for i in range(n):
        for j in range(n):
            sq = Rectangle(width=cell, height=cell, stroke_width=0.6, stroke_color=GREY_C,
                           fill_opacity=1, fill_color=lerp_color("#26263A", ATTENTION_COLOR, W[i, j] / vmax))
            sq.move_to([j * cell, -i * cell, 0])
            grid.add(sq)
            cells.append(sq)
            if n <= 8:
                grid.add(Text(f"{W[i, j]:.2f}", font_size=max(10, fs - 6),
                              color="#FFFFFF" if W[i, j] / vmax > 0.35 else "#9A9AB0").move_to(sq))
    rows = VGroup(*[txt(t, fs) for t in toks])
    cols = VGroup(*[txt(t, fs) for t in toks])
    for i, r in enumerate(rows):
        r.next_to([0, -i * cell, 0], LEFT, buff=cell / 2 + 0.15)
    for r in rows:
        if r.width > cell * 2.4:
            r.scale_to_fit_width(cell * 2.4)
    for j, c in enumerate(cols):
        if n > 10:           # wide maps: stand the column labels upright so they never collide
            c.rotate(PI / 2)
            if c.height > cell * 3.2:
                c.scale_to_fit_height(cell * 3.2)
            c.next_to([j * cell, 0, 0], UP, buff=cell / 2 + 0.08)
            continue
        if c.width > cell * 0.98:
            c.scale_to_fit_width(cell * 0.98)
        c.next_to([j * cell, 0, 0], UP, buff=cell / 2 + 0.15)
    q = (len(toks) - 1) if p["query"] is None else p["query"]
    best = int(np.argmax(W[q]))
    note = txt(f'"{toks[q]}" attends most to "{toks[best]}" ({W[q, best]:.0%})', 26, color=HIGHLIGHT_COLOR)
    whole = VGroup(grid, rows, cols)
    note.next_to(whole, DOWN, buff=0.35)
    all_ = VGroup(whole, note)
    s.fit(all_)
    s.play(FadeIn(rows), FadeIn(cols), run_time=0.6)
    s.play(LaggedStart(*[FadeIn(grid[k]) for k in range(len(grid))], lag_ratio=0.01), run_time=1.6)
    # outline the highlighted query row
    idx = [k for k, m in enumerate(grid) if isinstance(m, Rectangle)][q * n:(q + 1) * n]
    box = SurroundingRectangle(VGroup(*[grid[k] for k in idx]), color=HIGHLIGHT_COLOR, buff=0.02)
    s.play(Create(box), run_time=0.6)
    s.play(FadeIn(note, shift=UP * 0.15), run_time=0.6)


def _attention_data(p):
    if p.get("model"):
        from llmanim.hf import attention_from_model
        return attention_from_model(p["model"], p["text"], layer=p["layer"], head=p["head"])
    toks = list(p["tokens"])
    if p["weights"] == "auto":
        W = np.asarray(make_attention_weights(len(toks), n_heads=1, causal=p["causal"], seed=p["seed"]))
        W = W[0] if W.ndim == 3 else W
    else:
        W = np.asarray(p["weights"], dtype=float)
    return toks, W


@cross_check("attention")
def _att_check(d):
    errs = []
    if d.get("model"):
        if not d.get("text"):
            errs.append("'model' needs 'text' to run")
        return errs
    toks = d.get("tokens")
    if not toks:
        return ["give 'tokens' (or 'model' + 'text' to use a real model)"]
    w = d.get("weights", "auto")
    n = len(toks)
    if n > 20:
        errs.append("too many tokens for a legible heatmap (max 20)")
    if w != "auto":
        from llmanim.spec.registry import check_kind
        e = check_kind("matrix", w)
        if e:
            errs.append(f"'weights' {e}, or use \"auto\"")
        elif len(w) != n or len(w[0]) != n:
            errs.append(f"'weights' is {len(w)}x{len(w[0])} but there are {n} tokens (need {n}x{n})")
    q = d.get("query")
    if q is not None and not 0 <= q < n:
        errs.append(f"'query' {q} is out of range (0..{n - 1})")
    return errs


# ─────────────────────────────── charts ───────────────────────────────────────
@block("bar_chart", "Bars for a set of values. Give several 'frames' of values to animate "
       "changes over time (a bar race when 'sort' is on).",
       [P("labels", "list[str]", doc="One label per bar."),
        P("values", "any", doc="A list of numbers, or a list of such lists (one per frame)."),
        P("frames", "list[str]", None, "A caption per frame (e.g. years) when values has frames."),
        P("orientation", "str", "horizontal", "Bar direction.", choices=("horizontal", "vertical")),
        P("sort", "bool", False, "Order bars by value in every frame."),
        P("value_format", "str", "{:,.0f}", "Python format for value labels, e.g. '{:.1f}%'.")],
       {"type": "bar_chart", "heading": "Parameters (billions)",
        "labels": ["GPT-2", "GPT-3", "Llama 2", "Llama 3"], "values": [1.5, 175, 70, 405], "sort": True,
        "value_format": "{:,.1f}"}, "data")
def bar_chart(s, p):
    labels = p["labels"]
    vals = np.asarray(p["values"], dtype=float)
    frames = vals if vals.ndim == 2 else vals[None, :]
    vmax = float(frames.max()) or 1.0
    horizontal = p["orientation"] == "horizontal"
    n = len(labels)
    W, H = s.area_w * 0.9, s.area_h * 0.95
    colors = {l: PALETTE[i % len(PALETTE)] for i, l in enumerate(labels)}
    name_w = min(max(len(l) for l in labels) * 0.2 + 0.3, W * 0.35)

    def build(row):
        order = np.argsort(-row) if p["sort"] else np.arange(n)
        rank = {int(k): r for r, k in enumerate(order)}
        out = {}
        for i, l in enumerate(labels):
            v, r = row[i], rank[i]
            if horizontal:
                bh = min(0.7, H / (n * 1.5))
                step = min(H / n, bh * 1.5)
                y = H / 2 - bh / 2 - r * step - (H - n * step) / 2
                wmax = W - name_w - 1.6
                rect = Rectangle(width=max(v / vmax * wmax, 0.02), height=bh, stroke_width=0,
                                 fill_color=colors[l], fill_opacity=0.9)
                rect.move_to([-W / 2 + name_w + rect.width / 2, y, 0])
                name = txt(l, 22, color=WHITE).scale_to_fit_height(min(bh * 0.8, 0.4))
                name.next_to(rect.get_left(), LEFT, buff=0.15)
                val = txt(p["value_format"].format(v), 20, color=GREY_B).scale_to_fit_height(min(bh * 0.6, 0.3))
                val.next_to(rect.get_right(), RIGHT, buff=0.12)
            else:
                bw = min(0.9, W / (n * 1.5))
                step = min(W / n, bw * 1.5)
                x = -W / 2 + (W - n * step) / 2 + step / 2 + r * step
                hmax = H - 1.2
                rect = Rectangle(width=bw, height=max(v / vmax * hmax, 0.02), stroke_width=0,
                                 fill_color=colors[l], fill_opacity=0.9)
                rect.move_to([x, -H / 2 + 0.6 + rect.height / 2, 0])
                name = txt(l, 20, color=WHITE)
                if name.width > step * 1.1:
                    name.scale_to_fit_width(step * 1.1)
                name.next_to(rect.get_bottom(), DOWN, buff=0.12)
                val = txt(p["value_format"].format(v), 20, color=GREY_B)
                if val.width > step * 1.1:
                    val.scale_to_fit_width(step * 1.1)
                val.next_to(rect.get_top(), UP, buff=0.1)
            out[l] = VGroup(rect, name, val)
        return out

    cur = build(frames[0])
    group = VGroup(*cur.values())
    group.move_to(s.area_c)
    off = s.area_c
    for g in cur.values():
        g.shift(off)
    s.play(LaggedStart(*[FadeIn(g, shift=UP * 0.2) for g in cur.values()], lag_ratio=0.12), run_time=1.2)
    tag = None
    if p["frames"]:
        tag = txt(p["frames"][0], 44, color=GREY_C, bold=True).to_corner(DOWN + RIGHT).shift(UP * s.fh * 0.17)
        s.play(FadeIn(tag), run_time=0.3)
    for fi in range(1, len(frames)):
        nxt = build(frames[fi])
        for g in nxt.values():
            g.shift(off)
        anims = [Transform(cur[l], nxt[l]) for l in labels]
        if tag is not None:
            new_tag = txt(p["frames"][fi], 44, color=GREY_C, bold=True).move_to(tag)
            anims.append(Transform(tag, new_tag))
        s.play(*anims, run_time=1.4)


@cross_check("bar_chart")
def _bar_check(d):
    errs, n = [], len(d["labels"])
    v = d["values"]
    try:
        a = np.asarray(v, dtype=float)
    except Exception:  # noqa: BLE001
        return ["'values' must be numbers (or a list of lists of numbers)"]
    if a.ndim not in (1, 2) or a.shape[-1] != n:
        errs.append(f"'values' must have {n} numbers per frame (one per label); got shape {list(a.shape)}")
    elif a.ndim == 2 and d.get("frames") and len(d["frames"]) != a.shape[0]:
        errs.append(f"'frames' has {len(d['frames'])} entries but values has {a.shape[0]} frames")
    if n > 15:
        errs.append("too many bars to display legibly (max 15)")
    try:
        d.get("value_format", "{:,.0f}").format(1.5)
    except Exception:  # noqa: BLE001
        errs.append("'value_format' is not a valid Python format string, e.g. '{:.1f}'")
    return errs


@block("line_chart", "One or more lines over a shared x axis, drawn in sequence with a legend.",
       [P("x", "list[num]", doc="Shared x values."),
        P("series", "dict", doc="Mapping of series name to its list of y values."),
        P("x_label", "str", None, "X axis label."), P("y_label", "str", None, "Y axis label.")],
       {"type": "line_chart", "heading": "Training loss",
        "x": [0, 100, 200, 300, 400], "series": {"train": [4.2, 2.8, 2.1, 1.8, 1.7], "val": [4.3, 3.0, 2.4, 2.2, 2.2]},
        "x_label": "step", "y_label": "loss"}, "data")
def line_chart(s, p):
    x = np.asarray(p["x"], dtype=float)
    ys = {k: np.asarray(v, dtype=float) for k, v in p["series"].items()}
    allv = np.concatenate(list(ys.values()))
    pad = (allv.max() - allv.min() or 1) * 0.08
    ax = make_axes([x.min(), x.max()], [allv.min() - pad, allv.max() + pad], s.area_w * 0.85,
                   s.area_h * 0.78, y_numbers=True)
    parts = [ax]
    if p["x_label"]:
        parts.append(txt(p["x_label"], 22, color=GREY_B).next_to(ax.x_axis, DOWN, buff=0.55))
    if p["y_label"]:
        parts.append(txt(p["y_label"], 22, color=GREY_B).next_to(ax.y_axis, UP, buff=0.2))
    legend = VGroup()
    lines = []
    for i, (name, y) in enumerate(ys.items()):
        col = PALETTE[i % len(PALETTE)]
        line = VMobject(color=col, stroke_width=5)
        line.set_points_as_corners([ax.c2p(a, b) for a, b in zip(x, y)])
        lines.append(line)
        legend.add(VGroup(Line(ORIGIN_L, ORIGIN_L + RIGHT * 0.5, color=col, stroke_width=5),
                          txt(name, 22)).arrange(RIGHT, buff=0.2))
    legend.arrange(DOWN, aligned_edge=LEFT, buff=0.15)
    whole = VGroup(*parts, *lines)
    k = min(1.0, s.area_w / whole.width, s.area_h / whole.height)
    whole.scale(k).move_to(s.area_c)
    third = max(1, len(x) // 3)    # put the legend over whichever top corner has less data under it
    left_top = max(float(v[:third].max()) for v in ys.values())
    right_top = max(float(v[-third:].max()) for v in ys.values())
    if right_top <= left_top:
        legend.move_to(ax.get_corner(UR) + LEFT * (legend.width / 2 + 0.3) + DOWN * (legend.height / 2 + 0.25))
    else:
        legend.move_to(ax.get_corner(UL) + RIGHT * (legend.width / 2 + 0.5) + DOWN * (legend.height / 2 + 0.25))
    s.play(Create(ax), *[FadeIn(m) for m in parts[1:]], run_time=0.8)
    for ln in lines:
        s.play(Create(ln), run_time=1.4)
    s.play(FadeIn(legend), run_time=0.4)


ORIGIN_L = np.array([0.0, 0.0, 0.0])


@cross_check("line_chart")
def _line_check(d):
    errs, n = [], len(d["x"])
    if n < 2:
        errs.append("'x' needs at least 2 points")
    for k, v in d["series"].items():
        if not (isinstance(v, list) and len(v) == n and all(isinstance(a, (int, float)) for a in v)):
            errs.append(f"series {k!r} must be a list of {n} numbers (same length as 'x')")
    if not d["series"]:
        errs.append("'series' needs at least one line")
    return errs


@block("sampling", "How temperature, top-k and top-p reshape a next-token probability distribution.",
       [P("tokens", "list[str]", doc="Candidate next tokens (2-12)."),
        P("logits", "list[num]", doc="One raw logit per token."),
        P("temperature", "list[num]", [1.0], "Temperatures to step through, e.g. [1.0, 0.5, 2.0]."),
        P("top_k", "int", None, "Then keep only the k most likely tokens.", min=1),
        P("top_p", "num", None, "Then keep the smallest set with cumulative probability >= p.", min=0.01, max=1)],
       {"type": "sampling", "heading": "Temperature changes the odds",
        "tokens": ["Paris", "London", "Rome", "pizza", "cat"], "logits": [4.0, 2.6, 2.3, 0.4, -1.0],
        "temperature": [1.0, 0.4, 2.0], "top_k": 3}, "llm")
def sampling(s, p):
    toks = p["tokens"]
    logits = np.asarray(p["logits"], dtype=float)
    n = len(toks)
    ax = make_axes([-0.5, n - 0.5], [0, 1.0], s.area_w * 0.85, s.area_h * 0.62, x_numbers=False, y_numbers=False,
                   x_step=1, y_step=0.25)
    xs = list(range(n))
    labels = VGroup(*[txt(t, 22).next_to(ax.c2p(i, 0), DOWN, buff=0.2) for i, t in enumerate(toks)])

    def draw(probs, dim=None, label=""):
        cols = [(GREY_C if dim is not None and i in dim else EMB) for i in range(n)]
        b = VGroup(*[bars(ax, [i], [probs[i]], 0.7, cols[i])[0] for i in range(n)])
        v = VGroup(*[txt(f"{probs[i]:.0%}", 18).next_to(b[i], UP, buff=0.08) for i in range(n)])
        cap = txt(label, 28, color=HIGHLIGHT_COLOR).next_to(ax, UP, buff=0.35)
        return b, v, cap

    EMB = "#2196F3"
    temps = p["temperature"]
    b, v, cap = draw(softmax(logits, temperature=temps[0]), label=f"temperature = {temps[0]:g}")
    whole = VGroup(ax, labels, b, v, cap)
    k = min(1.0, s.area_w / whole.width, s.area_h / whole.height)
    # scale all around a common point so later frames line up
    shift = s.area_c - whole.get_center()
    mapping = (k, whole.get_center(), shift)

    def place(g):
        g.scale(k, about_point=mapping[1]).shift(mapping[2])
        return g

    for g in (ax, labels, b, v, cap):
        place(g)
    s.play(Create(ax), FadeIn(labels), run_time=0.6)
    s.play(FadeIn(b), FadeIn(v), FadeIn(cap), run_time=0.8)
    for T in temps[1:]:
        nb, nv, ncap = draw(softmax(logits, temperature=T), label=f"temperature = {T:g}")
        for g in (nb, nv, ncap):
            place(g)
        s.wait(0.5)
        s.play(Transform(b, nb), Transform(v, nv), Transform(cap, ncap), run_time=1.2)
    T = temps[-1]
    filt, tag = logits.copy(), []
    if p["top_k"]:
        filt = top_k_filter(filt, min(p["top_k"], n))
        tag.append(f"top-k = {p['top_k']}")
    if p["top_p"]:
        filt = top_p_filter(filt, p["top_p"])
        tag.append(f"top-p = {p['top_p']:g}")
    if tag:
        probs = softmax(filt, temperature=T)
        dim = {i for i in range(n) if not np.isfinite(filt[i])}
        nb, nv, ncap = draw(probs, dim=dim, label=f"T = {T:g}, " + ", ".join(tag) + "  (renormalised)")
        for g in (nb, nv, ncap):
            place(g)
        s.wait(0.5)
        s.play(Transform(b, nb), Transform(v, nv), Transform(cap, ncap), run_time=1.3)


@cross_check("sampling")
def _samp_check(d):
    errs, n = [], len(d["tokens"])
    if len(d["logits"]) != n:
        errs.append(f"'logits' has {len(d['logits'])} values but 'tokens' has {n}")
    if not 2 <= n <= 12:
        errs.append("use between 2 and 12 tokens")
    if any(t <= 0 for t in d.get("temperature", [1.0])):
        errs.append("temperatures must be > 0")
    if d.get("top_k") and d["top_k"] > n:
        errs.append(f"'top_k' {d['top_k']} is larger than the number of tokens ({n})")
    return errs


@preflight_check("attention")
def _att_pre(d, base_dir):
    """With a real model: fail early (before rendering) if the extras are missing or the text is too long."""
    if not d.get("model"):
        return []
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        from llmanim.hf import INSTALL_HINT
        return [INSTALL_HINT]
    from llmanim.hf import attention_from_model
    try:
        toks, _ = attention_from_model(d["model"], d["text"], layer=d.get("layer", -1), head=d.get("head", "mean"))
    except Exception as exc:  # noqa: BLE001
        return [f"could not run the model: {exc}"]
    if len(toks) > 20:
        return [f"the text is {len(toks)} tokens; a legible heatmap needs 20 or fewer - use a shorter text"]
    return []
