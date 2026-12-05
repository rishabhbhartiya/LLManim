"""Training dynamics, inference efficiency, alignment, real BPE, and images."""

from __future__ import annotations

import math
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
from manim import (DOWN, GREY_B, GREY_C, LEFT, RIGHT, UP, WHITE, Arrow, Create, DashedLine, Dot, Ellipse,
                   FadeIn, FadeOut, GrowArrow, Group, ImageMobject, Indicate, LaggedStart, Line, Rectangle,
                   RoundedRectangle, Transform, VGroup, VMobject)

from llmanim.base.utils import lerp_color
from llmanim.spec.registry import Param as P
from llmanim.spec.registry import block, cross_check, preflight_check
from llmanim.spec.ui import PALETTE, make_axes, txt
from llmanim.styles.colors import (ATTENTION_COLOR, EMBEDDING_COLOR, FFN_COLOR, HIGHLIGHT_COLOR,
                                   NEGATIVE_COLOR, OUTPUT_COLOR, TOKEN_COLOR)


# ═══════════════════════════ lr_schedule ══════════════════════════════════════
SCHEDULES = ("warmup_cosine", "warmup_linear", "constant", "step")


def lr_at(kind: str, t: np.ndarray, peak: float, total: int, warm: int, min_ratio: float) -> np.ndarray:
    lo = peak * min_ratio
    t = np.asarray(t, dtype=float)
    up = peak * np.minimum(t / max(warm, 1), 1.0)
    prog = np.clip((t - warm) / max(total - warm, 1), 0, 1)
    if kind == "warmup_cosine":
        post = lo + 0.5 * (peak - lo) * (1 + np.cos(np.pi * prog))
    elif kind == "warmup_linear":
        post = peak + (lo - peak) * prog
    elif kind == "constant":
        post = np.full_like(t, peak)
    else:                                   # step: x1, x0.3, x0.1
        post = peak * np.select([prog < 1 / 3, prog < 2 / 3], [1.0, 0.3], 0.1)
    return np.where(t < warm, up, post)


@block("lr_schedule", "Learning-rate schedules over training: linear warmup, then cosine / linear / step decay "
       "(or constant). Draw one or compare several.",
       [P("schedules", "list[str]", ["warmup_cosine"], "Which schedules to draw (1-4).",),
        P("peak_lr", "num", 3e-4, "Peak learning rate.", min=1e-9, max=10),
        P("steps", "int", 10000, "Total training steps.", min=100, max=10000000),
        P("warmup_steps", "int", 1000, "Warmup length.", min=0, max=10000000),
        P("min_lr_ratio", "num", 0.1, "Final lr as a fraction of the peak.", min=0, max=1)],
       {"type": "lr_schedule", "heading": "Warmup, then decay", "schedules": ["warmup_cosine", "warmup_linear"]}, "training")
def lr_schedule(s, p):
    T, W, peak = p["steps"], p["warmup_steps"], p["peak_lr"]
    xs = np.linspace(0, T, 400)
    ax = make_axes([0, T], [0, peak * 1.12], s.area_w * 0.8, s.area_h * 0.62, y_numbers=True, y_step=None)
    ax.move_to(s.area_c + DOWN * s.area_h * 0.05)
    parts = VGroup(ax,
                   txt("training step", 22, color=GREY_B).next_to(ax.x_axis, DOWN, buff=0.6),
                   txt("learning rate", 22, color=GREY_B).next_to(ax.get_corner(UP + LEFT), UP, buff=0.35).align_to(ax, LEFT))
    curves, legend = [], VGroup()
    for i, kind in enumerate(p["schedules"]):
        ys = lr_at(kind, xs, peak, T, W, p["min_lr_ratio"])
        line = VMobject(color=PALETTE[i % len(PALETTE)], stroke_width=5)
        line.set_points_as_corners([ax.c2p(a, b) for a, b in zip(xs, ys)])
        curves.append(line)
        legend.add(VGroup(Line(ORIGIN_X, ORIGIN_X + RIGHT * 0.5, color=PALETTE[i % len(PALETTE)], stroke_width=5),
                          txt(kind.replace("_", " "), 22)).arrange(RIGHT, buff=0.2))
    legend.arrange(DOWN, aligned_edge=LEFT, buff=0.15).next_to(ax, UP, buff=0.3).align_to(ax, RIGHT)
    mark = DashedLine(ax.c2p(W, 0), ax.c2p(W, peak * 1.05), color=HIGHLIGHT_COLOR, stroke_width=3) if 0 < W < T else None
    mark_lab = txt("warmup ends", 22, color=HIGHLIGHT_COLOR).next_to(mark, UP, buff=0.1) if mark is not None else None
    s.fit(VGroup(parts, *curves, legend))
    s.play(Create(ax), FadeIn(parts[1]), FadeIn(parts[2]), run_time=0.8)
    for c in curves:
        s.play(Create(c), run_time=1.6)
    if mark is not None:
        s.play(Create(mark), FadeIn(mark_lab), run_time=0.6)
    s.play(FadeIn(legend), run_time=0.4)


ORIGIN_X = np.array([0.0, 0.0, 0.0])


@cross_check("lr_schedule")
def _lr_check(d):
    errs = []
    bad = [k for k in d["schedules"] if k not in SCHEDULES]
    if bad or not 1 <= len(d["schedules"]) <= 4:
        errs.append(f"'schedules' needs 1-4 entries from {list(SCHEDULES)}" + (f"; unknown: {bad}" if bad else ""))
    if d["warmup_steps"] >= d["steps"]:
        errs.append(f"'warmup_steps' ({d['warmup_steps']}) must be smaller than 'steps' ({d['steps']})")
    return errs


# ═══════════════════════════ optimizer_race ═══════════════════════════════════
OPTIMIZERS = ("sgd", "momentum", "adam")


def optimizer_path(kind: str, ravine: float, steps: int, start=(-3.2, 0.8)) -> np.ndarray:
    """Path on f(x, y) = 0.5 (x^2 + ravine * y^2). Each optimizer uses its textbook-good setting."""
    a, b = 1.0, float(ravine)
    x = np.array(start, dtype=float)
    path, v, m, sq = [x.copy()], np.zeros(2), np.zeros(2), np.zeros(2)
    kap = math.sqrt(b / a)
    beta, lr_m = ((kap - 1) / (kap + 1)) ** 2, 4 / (math.sqrt(b) + math.sqrt(a)) ** 2
    for t in range(1, steps + 1):
        g = np.array([a * x[0], b * x[1]])
        if kind == "sgd":
            x = x - (2 / (b + a)) * g                    # the best constant learning rate
        elif kind == "momentum":
            v = beta * v - lr_m * g                      # heavy ball, optimally tuned
            x = x + v
        else:
            m = 0.9 * m + 0.1 * g
            sq = 0.999 * sq + 0.001 * g ** 2
            x = x - 0.25 * (m / (1 - 0.9 ** t)) / (np.sqrt(sq / (1 - 0.999 ** t)) + 1e-8)
        path.append(x.copy())
    return np.array(path)


@block("optimizer_race", "SGD, momentum and Adam racing down a steep ravine (a stretched bowl). SGD zig-zags, "
       "momentum builds speed along the valley, Adam adapts each direction. Each uses a well-tuned setting.",
       [P("optimizers", "list[str]", ["sgd", "momentum", "adam"], "Which optimizers to race (1-3)."),
        P("ravine", "num", 30, "How stretched the bowl is (condition number).", min=4, max=80),
        P("steps", "int", 40, "Update steps.", min=10, max=100)],
       {"type": "optimizer_race", "heading": "Optimizers on a ravine"}, "training")
def optimizer_race(s, p):
    kinds, b = p["optimizers"], p["ravine"]
    paths = {k: optimizer_path(k, b, p["steps"]) for k in kinds}
    ax = make_axes([-4, 4], [-1.4, 1.4], s.area_w * 0.8, s.area_h * 0.62, x_numbers=False, y_numbers=False)
    ax.move_to(s.area_c + DOWN * s.area_h * 0.04)
    ux, uy = ax.x_axis.unit_size, ax.y_axis.unit_size
    contours = VGroup()
    f0 = 0.5 * (optimizer_path('sgd', b, 0)[0][0] ** 2 + b * optimizer_path('sgd', b, 0)[0][1] ** 2)
    for lvl in (0.3, 1.2, 3.5, 7.0, f0):
        rx, ry = math.sqrt(2 * lvl), math.sqrt(2 * lvl / b)
        contours.add(Ellipse(width=2 * rx * ux, height=2 * ry * uy, color=GREY_C, stroke_width=1.8, stroke_opacity=0.55).move_to(ax.c2p(0, 0)))
    goal = Dot(ax.c2p(0, 0), radius=0.09, color=HIGHLIGHT_COLOR)
    cols = {"sgd": OUTPUT_COLOR, "momentum": TOKEN_COLOR, "adam": EMBEDDING_COLOR}
    names = {"sgd": "SGD", "momentum": "SGD + momentum", "adam": "Adam"}
    lines = {}
    for k in kinds:
        v = VMobject(color=cols[k], stroke_width=4)
        v.set_points_as_corners([ax.c2p(*pt) for pt in paths[k]])
        lines[k] = v
    finals = {k: 0.5 * (paths[k][-1][0] ** 2 + b * paths[k][-1][1] ** 2) for k in kinds}
    legend = VGroup(*[VGroup(Line(ORIGIN_X, ORIGIN_X + RIGHT * 0.5, color=cols[k], stroke_width=5),
                             txt(f"{names[k]}   final loss {finals[k]:.3f}", 22)).arrange(RIGHT, buff=0.2) for k in kinds])
    legend.arrange(DOWN, aligned_edge=LEFT, buff=0.15).next_to(ax, DOWN, buff=1.0)
    start = Dot(ax.c2p(*paths[kinds[0]][0]), radius=0.1, color=WHITE)
    s.fit(VGroup(ax, contours, legend))
    s.play(FadeIn(ax), FadeIn(contours), FadeIn(goal), FadeIn(start), run_time=0.8)
    s.play(*[Create(lines[k], rate_func=lambda t: t) for k in kinds], run_time=4.5)
    s.play(FadeIn(legend, shift=UP * 0.1), run_time=0.6)


@cross_check("optimizer_race")
def _opt_check(d):
    bad = [k for k in d["optimizers"] if k not in OPTIMIZERS]
    if bad or not 1 <= len(d["optimizers"]) <= 3 or len(set(d["optimizers"])) != len(d["optimizers"]):
        return [f"'optimizers' needs 1-3 distinct entries from {list(OPTIMIZERS)}" + (f"; unknown: {bad}" if bad else "")]
    return []


# ═══════════════════════════ speculative_decoding ═════════════════════════════
@block("speculative_decoding", "Speculative decoding: a small draft model guesses several tokens, and the big model "
       "checks them all in ONE pass, keeping the correct prefix. Faster generation with identical output.",
       [P("context", "str", "The capital of France is", "Text generated so far."),
        P("draft", "list[str]", ["Paris", ",", "a", "city", "of"], "Tokens proposed by the draft model (2-6)."),
        P("accepted", "int", 2, "How many draft tokens the big model accepts.", min=0),
        P("correction", "str", "which", "The token the big model supplies at the first rejection.")],
       {"type": "speculative_decoding", "heading": "Speculative decoding"}, "inference")
def speculative_decoding(s, p):
    draft, acc = p["draft"], min(p["accepted"], len(p["draft"]))
    k = len(draft)
    bw, bh = 1.35, 0.62

    def box(label, col):
        r = RoundedRectangle(width=bw, height=bh, corner_radius=0.12, stroke_color=col, stroke_width=2.8, fill_color=col, fill_opacity=0.16)
        t = txt(label, 22)
        if t.width > bw * 0.85:
            t.scale_to_fit_width(bw * 0.85)
        return VGroup(r, t.move_to(r))

    ctx = txt(f"“{p['context']}”", 26, color=GREY_B)
    draft_row = VGroup(*[box(t, EMBEDDING_COLOR) for t in draft]).arrange(RIGHT, buff=0.2)
    small = txt("draft model (small, fast) guesses ahead", 24, color=EMBEDDING_COLOR)
    big = txt("big model checks all of them in one forward pass", 24, color=ATTENTION_COLOR)
    result = VGroup(*[box(t, TOKEN_COLOR) for t in draft[:acc]])
    if acc < k:
        result.add(box(p["correction"], HIGHLIGHT_COLOR))
    elif p["correction"]:
        result.add(box(p["correction"], HIGHLIGHT_COLOR))
    result.arrange(RIGHT, buff=0.2)
    gained = acc + 1
    summary = txt(f"{gained} token{'s' if gained != 1 else ''} from one big-model pass  (normally 1)", 28, color=HIGHLIGHT_COLOR, bold=True)
    col = VGroup(ctx, small, draft_row, big, result, summary).arrange(DOWN, buff=0.5)
    s.fit(col)
    s.play(FadeIn(ctx), FadeIn(small), run_time=0.6)
    s.play(LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in draft_row], lag_ratio=0.25), run_time=1.4)
    s.play(FadeIn(big), run_time=0.5)
    marks = []
    for i, b in enumerate(draft_row):
        if i < acc:
            col_i, sym = TOKEN_COLOR, "✓"
        elif i == acc:
            col_i, sym = NEGATIVE_COLOR, "✗"
        else:
            col_i, sym = GREY_C, "·"
        tick = txt(sym, 26, color=col_i, bold=True).next_to(b, DOWN, buff=0.08)
        marks.append(tick)
        anims = [b[0].animate.set_stroke(col_i).set_fill(col_i, 0.2), FadeIn(tick)]
        if i > acc:
            anims.append(b.animate.set_opacity(0.35))
        s.play(*anims, run_time=0.45)
    s.wait(0.3)
    s.play(FadeIn(result, shift=UP * 0.15), run_time=0.8)
    s.play(FadeIn(summary, shift=UP * 0.1), run_time=0.6)


@cross_check("speculative_decoding")
def _spec_check(d):
    errs = []
    if not 2 <= len(d["draft"]) <= 6:
        errs.append("use between 2 and 6 draft tokens")
    if d["accepted"] > len(d["draft"]):
        errs.append(f"'accepted' ({d['accepted']}) cannot exceed the number of draft tokens ({len(d['draft'])})")
    return errs


# ═══════════════════════════ flash_attention ══════════════════════════════════
@block("flash_attention", "FlashAttention: the N x N attention matrix is computed tile by tile in fast on-chip memory "
       "with a running softmax, so it is never written out in full. Same result, far less memory traffic.",
       [P("tiles", "int", 4, "Tiles per side of the matrix (2-8).", min=2, max=8),
        P("context", "int", 4096, "Sequence length N, for the memory figures.", min=64, max=10000000)],
       {"type": "flash_attention", "heading": "FlashAttention"}, "inference")
def flash_attention(s, p):
    n, N = p["tiles"], p["context"]
    cell = 3.2 / n

    def grid(col):
        g = VGroup()
        for r in range(n):
            for c in range(n):
                g.add(Rectangle(width=cell, height=cell, stroke_width=1.2, stroke_color=GREY_C, fill_color=col, fill_opacity=0.04)
                      .move_to([c * cell, -r * cell, 0]))
        return g

    left, right = grid(GREY_C), grid(GREY_C)
    lt = txt("standard attention", 26, color=OUTPUT_COLOR, bold=True)
    rt = txt("FlashAttention", 26, color=TOKEN_COLOR, bold=True)
    gb = N * N * 2 / 1e9
    lcap = txt(textwrap.fill(f"writes all {N * N:,} scores to GPU memory ({gb:.2f} GB per head at fp16)" if gb >= 0.01
                             else f"writes all {N * N:,} scores to GPU memory", 38), 22, color=GREY_B)
    rcap = txt(textwrap.fill("one tile at a time stays in fast SRAM; a running max and sum fix the softmax", 38), 22, color=GREY_B)
    for c in (lcap, rcap):
        if c.width > 6.4:
            c.scale_to_fit_width(6.4)
    lblock = VGroup(lt, left, lcap).arrange(DOWN, buff=0.3)
    rblock = VGroup(rt, right, rcap).arrange(DOWN, buff=0.3)
    both = VGroup(lblock, rblock).arrange(RIGHT, buff=1.0, aligned_edge=UP)
    foot = txt(f"memory grows with N²  vs  only O(N):  {N * N:,}  vs  {N:,} numbers per row block", 24, color=HIGHLIGHT_COLOR)
    if foot.width > s.area_w * 0.95:
        foot.scale_to_fit_width(s.area_w * 0.95)
    whole = VGroup(both, foot).arrange(DOWN, buff=0.5)
    s.fit(whole, grow=1.6)
    s.play(FadeIn(lt), FadeIn(left), FadeIn(rt), FadeIn(right), run_time=0.7)
    s.play(*[sq.animate.set_fill(OUTPUT_COLOR, 0.55) for sq in left], FadeIn(lcap), run_time=1.0)
    order = [right[r * n + c] for r in range(n) for c in range(n)]
    s.play(FadeIn(rcap), run_time=0.4)
    for sq in order:
        s.play(sq.animate.set_fill(TOKEN_COLOR, 0.65).set_stroke(HIGHLIGHT_COLOR, 3), run_time=max(0.08, 2.4 / len(order)))
        s.play(sq.animate.set_stroke(GREY_C, 1.2), run_time=0.04)
    s.play(FadeIn(foot, shift=UP * 0.1), run_time=0.6)


# ═══════════════════════════ preference_pairs ═════════════════════════════════
@block("preference_pairs", "Learning from human preferences: for one prompt, annotators prefer one answer over another. "
       "RLHF trains a reward model on such pairs; DPO skips the reward model and optimises the preference directly.",
       [P("prompt", "str", "Explain gravity to a child.", "The prompt both answers respond to."),
        P("chosen", "str", "Gravity is the invisible pull that keeps us on the ground.", "The answer annotators preferred."),
        P("rejected", "str", "Gravity is described by general relativity as spacetime curvature.", "The answer they rejected."),
        P("reward_chosen", "num", 2.1, "Reward-model score of the chosen answer."),
        P("reward_rejected", "num", -0.8, "Reward-model score of the rejected answer."),
        P("method", "str", "rlhf", "Which training recipe to describe.", choices=("rlhf", "dpo"))],
       {"type": "preference_pairs", "heading": "Learning from preferences"}, "alignment")
def preference_pairs(s, p):
    def card(title, text, col, reward):
        w = 5.2
        body = txt(textwrap.fill(text, 34), 22, color=WHITE)
        if body.width > w - 0.5:
            body.scale_to_fit_width(w - 0.5)
        head = txt(title, 24, color=col, bold=True)
        score = txt(f"reward  {reward:+.1f}", 24, color=col)
        inner = VGroup(head, body, score).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        rect = RoundedRectangle(width=max(inner.width + 0.6, w), height=inner.height + 0.6, corner_radius=0.18,
                                stroke_color=col, stroke_width=3, fill_color=col, fill_opacity=0.1).move_to(inner)
        return VGroup(rect, inner), score

    prompt = txt(f"Prompt: {p['prompt']}", 28, color=GREY_B)
    c1, s1 = card("✓ chosen", p["chosen"], TOKEN_COLOR, p["reward_chosen"])
    c2, s2 = card("✗ rejected", p["rejected"], NEGATIVE_COLOR, p["reward_rejected"])
    cards = VGroup(c1, c2).arrange(RIGHT, buff=0.6, aligned_edge=UP)
    if p["method"] == "rlhf":
        line = "Reward model learns  r(chosen) > r(rejected).  PPO then nudges the policy toward higher reward."
    else:
        line = "DPO has no reward model: it raises the likelihood of the chosen answer and lowers the rejected one."
    out = txt(textwrap.fill(line, 70), 24, color=HIGHLIGHT_COLOR)
    whole = VGroup(prompt, cards, out).arrange(DOWN, buff=0.55)
    s.fit(whole)
    s.play(FadeIn(prompt), run_time=0.6)
    s.play(FadeIn(c1, shift=UP * 0.15), run_time=0.7)
    s.play(FadeIn(c2, shift=UP * 0.15), run_time=0.7)
    s.play(Indicate(s1, color=TOKEN_COLOR), Indicate(s2, color=NEGATIVE_COLOR), run_time=0.9)
    s.play(FadeIn(out, shift=UP * 0.1), run_time=0.8)


# ═══════════════════════════ bpe_train ════════════════════════════════════════
def bpe_merges(words: dict, n_merges: int):
    """Learn BPE merges from {word: count}. Returns (initial, steps) where each step is
    (pair, pair_count, top_pairs, segmentation_after). Deterministic: ties go to the first pair seen."""
    seg = {w: list(w) for w in words}
    initial = {w: list(sym) for w, sym in seg.items()}
    steps = []
    for _ in range(n_merges):
        counts = Counter()
        order = {}
        for w, sym in seg.items():
            for pair in zip(sym, sym[1:]):
                counts[pair] += words[w]
                order.setdefault(pair, len(order))
        if not counts:
            break
        top = sorted(counts.items(), key=lambda kv: (-kv[1], order[kv[0]]))
        pair, cnt = top[0]
        for w, sym in seg.items():
            out, i = [], 0
            while i < len(sym):
                if i + 1 < len(sym) and (sym[i], sym[i + 1]) == pair:
                    out.append(sym[i] + sym[i + 1])
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            seg[w] = out
        steps.append((pair, cnt, top[:4], {w: list(v) for w, v in seg.items()}))
    return initial, steps


@block("bpe_train", "Byte-pair encoding, learned for real: starting from single characters, repeatedly merge the most "
       "frequent adjacent pair. Runs the actual algorithm on the word counts you give it.",
       [P("words", "dict", {"low": 5, "lower": 2, "newest": 6, "widest": 3}, "Word counts, e.g. {low: 5, lower: 2} (2-6 words)."),
        P("merges", "int", 5, "How many merges to learn.", min=1, max=10)],
       {"type": "bpe_train", "heading": "Learning a vocabulary with BPE"}, "llm")
def bpe_train(s, p):
    words = p["words"]
    initial, steps = bpe_merges(words, p["merges"])
    merged_color = {}

    def rows(seg, hl=None, new=None):
        g = VGroup()
        for w, syms in seg.items():
            line = VGroup()
            for sym in syms:
                col = merged_color.get(sym, GREY_C) if len(sym) > 1 else GREY_C
                if hl and sym in hl:
                    col = HIGHLIGHT_COLOR
                width = max(0.55, 0.26 * len(sym) + 0.32)
                r = RoundedRectangle(width=width, height=0.5, corner_radius=0.1, stroke_color=col, stroke_width=2.4,
                                     fill_color=col, fill_opacity=0.22)
                t = txt(sym, 22)
                line.add(VGroup(r, t.move_to(r)))
            line.arrange(RIGHT, buff=0.08)
            cnt = txt(f"×{words[w]}", 20, color=GREY_B)
            g.add(VGroup(cnt, line).arrange(RIGHT, buff=0.4))
        g.arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        return g

    def pairs_panel(step_no, top, chosen):
        lines = VGroup(txt(f"merge {step_no}: most frequent pair", 24, color=GREY_B))
        for pair, cnt in top:
            col = HIGHLIGHT_COLOR if pair == chosen else WHITE
            lines.add(txt(f"{pair[0]} + {pair[1]}   →   {cnt}", 24, color=col, bold=(pair == chosen)))
        return lines.arrange(DOWN, aligned_edge=LEFT, buff=0.22)

    cur_rows = rows(initial)
    panel0 = txt("start: every word is a list of single characters", 24, color=GREY_B)
    layout = VGroup(cur_rows, pairs_panel(1, steps[0][2], steps[0][0]) if steps else VGroup()).arrange(RIGHT, buff=1.0, aligned_edge=UP)
    vocab = txt("learned tokens: " + "  ".join(a + b for (a, b), *_ in steps), 26, color=TOKEN_COLOR, bold=True)
    whole = VGroup(layout, vocab).arrange(DOWN, buff=0.6)
    s.fit(whole)
    anchor = cur_rows.get_center()
    right_anchor = layout[1].get_left()
    s.play(FadeIn(cur_rows), run_time=0.8)
    for no, (pair, cnt, top, seg_after) in enumerate(steps, 1):
        merged_color[pair[0] + pair[1]] = PALETTE[(no - 1) % len(PALETTE)]
        panel = pairs_panel(no, top, pair)
        panel.scale(layout[1].height / max(panel.height, 1e-6) if panel.height > layout[1].height * 1.3 else 1.0)
        panel.move_to(layout[1].get_center())
        hl = rows(cur_seg(initial, steps, no - 1), hl={pair[0], pair[1]})
        hl.scale_to_fit_height(cur_rows.height) if abs(hl.height - cur_rows.height) > 0.05 else None
        hl.move_to(anchor)
        nxt = rows(seg_after)
        nxt.scale_to_fit_height(cur_rows.height) if abs(nxt.height - cur_rows.height) > 0.05 else None
        nxt.move_to(anchor)
        s.play(FadeIn(panel, shift=LEFT * 0.1), FadeOut(cur_rows), FadeIn(hl), run_time=0.7)
        s.wait(0.5)
        s.play(FadeOut(hl), FadeIn(nxt), FadeOut(panel), run_time=0.8)
        cur_rows = nxt
    s.play(FadeIn(vocab, shift=UP * 0.1), run_time=0.7)


def cur_seg(initial, steps, upto):
    """Segmentation after the first *upto* merges."""
    return initial if upto == 0 else steps[upto - 1][3]


@cross_check("bpe_train")
def _bpe_train_check(d):
    w = d["words"]
    errs = []
    if not 2 <= len(w) <= 6:
        errs.append("use between 2 and 6 words")
    if any(not isinstance(k, str) or not k or len(k) > 10 for k in w):
        errs.append("each word must be non-empty text of at most 10 characters")
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in w.values()):
        errs.append("each word count must be a whole number >= 1")
    if not errs:
        _, steps = bpe_merges(w, d["merges"])
        if len(steps) < d["merges"]:
            errs.append(f"only {len(steps)} merge(s) are possible with these words; lower 'merges'")
    return errs


# ═══════════════════════════ image ════════════════════════════════════════════
@block("image", "Show an image file (a logo, a diagram, a screenshot, a chart exported elsewhere), scaled to fit.",
       [P("path", "str", doc="Path to a PNG or JPG, relative to the spec file."),
        P("caption", "str", None, "Optional caption under the image.")],
       {"type": "image", "path": "logo.png"}, "core")
def image(s, p):
    img = ImageMobject(str(s.resolve_path(p["path"])))
    group = Group(img)                       # Group, not VGroup: an image is not a vector mobject
    if p["caption"]:
        cap = txt(textwrap.fill(p["caption"], 60), 26, color=GREY_B)
        cap.next_to(img, DOWN, buff=0.3)
        group = Group(img, cap)
    k = min(s.area_w / group.width, s.area_h / group.height, 2.5)
    group.scale(k).move_to(s.area_c)
    s.play(FadeIn(group, shift=UP * 0.1), run_time=0.8)


@preflight_check("image")
def _image_pre(d, base_dir):
    path = Path(d["path"])
    path = path if path.is_absolute() else Path(base_dir) / path
    if not path.exists():
        return [f"image file not found: {path}"]
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
    except Exception as exc:  # noqa: BLE001
        return [f"cannot read {path.name} as an image: {exc}"]
    return []
