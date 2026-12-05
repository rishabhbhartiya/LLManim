"""Interpretability scenes: logit lens, induction heads, attention-head patterns."""

from __future__ import annotations

import numpy as np
from manim import (DOWN, GREY_B, GREY_C, LEFT, RIGHT, UP, WHITE, Create, CurvedArrow, DashedVMobject,
                   FadeIn, FadeOut, Indicate, LaggedStart, Rectangle, RoundedRectangle,
                   SurroundingRectangle, Transform, VGroup)

from llmanim.base.utils import lerp_color
from llmanim.spec.registry import Param as P
from llmanim.spec.registry import block, check_kind, cross_check, preflight_check
from llmanim.spec.ui import PALETTE, txt
from llmanim.styles.colors import (ATTENTION_COLOR, EMBEDDING_COLOR, FFN_COLOR, HIGHLIGHT_COLOR,
                                   OUTPUT_COLOR, TOKEN_COLOR)



def swap(s, old, new, *extra, run_time=0.5):
    """Replace one caption with another by cross-fading (Transform between texts scrambles the letters)."""
    s.play(FadeOut(old, shift=UP * 0.08), FadeIn(new, shift=UP * 0.08), *extra, run_time=run_time)
    return new


# ═══════════════════════════ logit lens ═══════════════════════════════════════
def synthetic_lens(layers: int, n_cand: int, answer: int, seed: int) -> np.ndarray:
    """Illustrative data: a distractor leads early, the answer overtakes it in the later layers."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, layers)
    logits = rng.normal(0, 0.35, (layers, n_cand))
    logits[:, answer] += 5.0 / (1 + np.exp(-(t - 0.62) * 10)) - 0.8
    logits[:, (answer + 1) % n_cand] += 2.4 * (1 - t)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def lens_summary(probs: np.ndarray, answer: int):
    """(first layer where the answer is top-1 and stays top-1, or None)."""
    top = probs.argmax(axis=1)
    stable = None
    for i in range(len(top) - 1, -1, -1):
        if top[i] == answer:
            stable = i
        else:
            break
    return stable


@block("logit_lens", "The logit lens: decode every layer's residual stream as if it were the output, and "
       "watch the right answer emerge as depth increases. Use your own numbers, an illustrative curve, or "
       "a real model (model + text).",
       [P("prompt", "str", "The Eiffel Tower is in the city of", "The text the model is completing."),
        P("candidates", "list[str]", ["Paris", "London", "Rome", "Berlin", "the"], "Tokens to track (2-8)."),
        P("probs", "any", None, "Matrix [layers x candidates] of probabilities. Omit for an illustrative curve."),
        P("layers", "int", 12, "Layers, for the illustrative curve.", min=4, max=40),
        P("answer", "str", None, "The correct candidate (default: the first)."),
        P("seed", "int", 3, "Seed for the illustrative curve."),
        P("model", "str", None, "Hugging Face causal LM id; needs `pip install llmanim[hf]`."),
        P("text", "str", None, "Text to run through 'model' (defaults to 'prompt').")],
       {"type": "logit_lens", "heading": "The logit lens"}, "interpretability")
def logit_lens(s, p):
    cands, ans_name = list(p["candidates"]), p["answer"] or p["candidates"][0]
    if p["model"]:
        from llmanim.hf import logit_lens_from_model
        cands, probs = logit_lens_from_model(p["model"], p["text"] or p["prompt"], cands)
    elif p["probs"] is not None:
        probs = np.asarray(p["probs"], dtype=float)
    else:
        probs = synthetic_lens(p["layers"], len(cands), cands.index(ans_name), p["seed"])
    L, C = probs.shape
    ans = cands.index(ans_name)
    cell_h = float(np.clip(s.area_h * 0.5 / L, 0.14, 0.5))
    cell_w = float(np.clip(s.area_w * 0.6 / C, 0.7, 1.6))
    fs = int(np.clip(cell_h * 46, 11, 22))
    vmax = float(probs.max()) or 1.0
    grid, cells = VGroup(), []
    for r in range(L):
        for c in range(C):
            sq = Rectangle(width=cell_w, height=cell_h, stroke_width=0.6, stroke_color=GREY_C, fill_opacity=1,
                           fill_color=lerp_color("#26263A", EMBEDDING_COLOR, probs[r, c] / vmax))
            sq.move_to([c * cell_w, r * cell_h, 0])          # layer 0 at the bottom, like the model
            cells.append(sq)
            grid.add(sq)
    row_groups = [VGroup(*cells[r * C:(r + 1) * C]) for r in range(L)]
    tops = probs.argmax(axis=1)
    step = max(1, round(L / 12))
    labels = VGroup()
    for r in range(0, L, step):
        labels.add(txt(f"layer {r}" if r else "layer 0", fs, color=GREY_B).next_to(row_groups[r], LEFT, buff=0.2))
    winners = VGroup(*[txt(cands[tops[r]], fs, color=HIGHLIGHT_COLOR if tops[r] == ans else GREY_B)
                       .next_to(row_groups[r], RIGHT, buff=0.2) for r in range(L)])
    heads = VGroup(*[txt(cands[c], int(np.clip(cell_w * 22, 14, 24)), color=HIGHLIGHT_COLOR if c == ans else WHITE,
                         bold=(c == ans)).next_to(grid, DOWN, buff=0.15).set_x(c * cell_w + grid.get_left()[0] + cell_w / 2)
                     for c in range(C)])
    prompt = txt(f"“{p['prompt']} …”", 26, color=WHITE).next_to(grid, UP, buff=0.35)
    first = lens_summary(probs, ans)
    msg = (f"“{ans_name}” is the top guess from layer {first} on" if first is not None
           else f"“{ans_name}” never becomes the top guess")
    note = txt(msg, 28, color=HIGHLIGHT_COLOR, bold=True).next_to(heads, DOWN, buff=0.3)
    whole = VGroup(grid, labels, winners, heads, prompt, note)
    s.fit(whole)
    s.play(FadeIn(prompt), FadeIn(heads), FadeIn(labels), run_time=0.7)
    marks = VGroup()
    for r in range(L):
        mark = SurroundingRectangle(cells[r * C + tops[r]], color=HIGHLIGHT_COLOR if tops[r] == ans else GREY_B,
                                    buff=0.0, stroke_width=2.5)
        marks.add(mark)
        s.play(FadeIn(row_groups[r], shift=UP * 0.08), Create(mark), FadeIn(winners[r]),
               run_time=max(0.12, 3.0 / L))
    s.play(FadeIn(note, shift=UP * 0.12), run_time=0.6)


@cross_check("logit_lens")
def _lens_check(d):
    errs, c = [], d["candidates"]
    if not 2 <= len(c) <= 8:
        errs.append("use between 2 and 8 candidates")
    if len(set(c)) != len(c):
        errs.append("candidates must be distinct")
    if d.get("answer") and d["answer"] not in c:
        errs.append(f"'answer' {d['answer']!r} must be one of the candidates {c}")
    if d.get("model"):
        return errs
    if d.get("probs") is not None:
        e = check_kind("matrix", d["probs"])
        if e:
            errs.append(f"'probs' {e}")
        else:
            m = np.asarray(d["probs"], dtype=float)
            if m.shape[1] != len(c):
                errs.append(f"'probs' has {m.shape[1]} columns but there are {len(c)} candidates")
            if not 2 <= m.shape[0] <= 48:
                errs.append("'probs' needs between 2 and 48 rows (layers)")
            if (m < 0).any() or (m > 1).any():
                errs.append("'probs' values must be probabilities between 0 and 1")
    return errs


@preflight_check("logit_lens")
def _lens_pre(d, base_dir):
    if not d.get("model"):
        return []
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        from llmanim.hf import INSTALL_HINT
        return [INSTALL_HINT]
    from llmanim.hf import logit_lens_from_model
    try:
        logit_lens_from_model(d["model"], d.get("text") or d["prompt"], d["candidates"])
    except Exception as exc:  # noqa: BLE001
        return [f"could not run the model: {exc}"]
    return []


# ═══════════════════════════ induction heads ══════════════════════════════════
def find_induction(tokens):
    """Index i of the latest earlier copy of the last token whose successor exists, else None."""
    j = len(tokens) - 1
    for i in range(j - 2, -1, -1):
        if tokens[i] == tokens[j] and i + 1 < j:
            return i
    return None


@block("induction_heads", "Induction heads, the circuit behind in-context copying: when the text repeats "
       "'[A][B] ... [A]', a previous-token head and an induction head team up to predict '[B]'.",
       [P("tokens", "list[str]", ["Harry", "Potter", "was", "odd", ".", "Then", "Harry"],
          "A token sequence whose LAST token also appeared earlier (with a token after it), 4-14 tokens.")],
       {"type": "induction_heads", "heading": "How models copy from context"}, "interpretability")
def induction_heads(s, p):
    toks = p["tokens"]
    j, i = len(toks) - 1, find_induction(toks)
    n = len(toks)
    bw, bh, gap = 1.35, 0.62, 0.18
    boxes = VGroup()
    for k, t in enumerate(toks):
        col = EMBEDDING_COLOR if k in (i, j) else (TOKEN_COLOR if k == i + 1 else GREY_C)
        r = RoundedRectangle(width=bw, height=bh, corner_radius=0.12, stroke_color=col, stroke_width=2.6,
                             fill_color=col, fill_opacity=0.15)
        lab = txt(t, 22)
        if lab.width > bw * 0.85:
            lab.scale_to_fit_width(bw * 0.85)
        boxes.add(VGroup(r, lab.move_to(r)))
    slot_r = RoundedRectangle(width=bw, height=bh, corner_radius=0.12, stroke_color=HIGHLIGHT_COLOR,
                              stroke_width=2.4, fill_opacity=0)
    slot = VGroup(DashedVMobject(slot_r, num_dashes=24), txt("?", 24, color=HIGHLIGHT_COLOR).move_to(slot_r))
    row = VGroup(*boxes, slot).arrange(RIGHT, buff=gap)
    names = VGroup(txt("A", 24, color=EMBEDDING_COLOR, bold=True).next_to(boxes[i], DOWN, buff=0.12),
                   txt("B", 24, color=TOKEN_COLOR, bold=True).next_to(boxes[i + 1], DOWN, buff=0.12),
                   txt("A", 24, color=EMBEDDING_COLOR, bold=True).next_to(boxes[j], DOWN, buff=0.12))
    prev_arrow = CurvedArrow(boxes[i + 1].get_top(), boxes[i].get_top(), angle=PI_C, color=ATTENTION_COLOR, stroke_width=4)
    ind_arrow = CurvedArrow(boxes[j].get_bottom() + DOWN * 0.45, boxes[i + 1].get_bottom() + DOWN * 0.45,
                            angle=-PI_C / 1.3, color=HIGHLIGHT_COLOR, stroke_width=4)
    copy_arrow = CurvedArrow(boxes[i + 1].get_top() + UP * 0.05, slot.get_top(), angle=-PI_C / 1.6, color=TOKEN_COLOR, stroke_width=4)
    whole = VGroup(row, names, prev_arrow, ind_arrow, copy_arrow)
    cap_h = 0.9

    def caption(text, color=WHITE):
        c = txt(text, 26, color=color)
        if c.width > s.area_w * 0.95:
            c.scale_to_fit_width(s.area_w * 0.95)
        return c
    s.fit(whole, h=s.area_h - cap_h)
    whole.shift(UP * cap_h * 0.35)
    def place_cap(c):
        return c.move_to(s.area_c + DOWN * (s.area_h / 2 - 0.2))
    s.play(LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in boxes], lag_ratio=0.08), FadeIn(slot), run_time=1.2)
    cap = place_cap(caption("A pair [A][B] appeared earlier in the text …"))
    s.play(FadeIn(names[0]), FadeIn(names[1]), FadeIn(cap), run_time=0.6)
    s.wait(0.5)
    s.play(FadeIn(names[2]), run_time=0.4)
    cap = swap(s, cap, place_cap(caption("… and now [A] shows up again. What comes next?", HIGHLIGHT_COLOR)))
    s.wait(0.6)
    cap = swap(s, cap, place_cap(caption("Step 1, previous-token head: B records that A came right before it", ATTENTION_COLOR)),
               Create(prev_arrow), run_time=1.0)
    s.wait(0.6)
    cap = swap(s, cap, place_cap(caption("Step 2, induction head: the new A finds the old A, and looks at the token after it", HIGHLIGHT_COLOR)),
               Create(ind_arrow), run_time=1.1)
    s.wait(0.6)
    guess = txt(toks[i + 1], 22, color=TOKEN_COLOR, bold=True).move_to(slot[1])
    swap(s, cap, place_cap(caption(f"Prediction: “{toks[i + 1]}”. The model copies what followed last time", TOKEN_COLOR)),
         Create(copy_arrow), Transform(slot[1], guess), run_time=1.1)


PI_C = 2.1


@cross_check("induction_heads")
def _ind_check(d):
    t = d["tokens"]
    if not 4 <= len(t) <= 14:
        return ["use between 4 and 14 tokens"]
    if find_induction(t) is None:
        return [f"the last token {t[-1]!r} must also appear earlier, with at least one token after that earlier "
                f"occurrence and before the end (e.g. [..., 'Harry', 'Potter', ..., 'Harry'])"]
    return []


# ═══════════════════════════ attention patterns ═══════════════════════════════
PATTERNS = ("previous_token", "self", "first_token", "uniform", "local_window", "induction")
PATTERN_INFO = {
    "previous_token": ("previous-token head", "each token looks one step back"),
    "self": ("self head", "each token looks at itself"),
    "first_token": ("attention-sink head", "everything parks its attention on the first token"),
    "uniform": ("broad head", "each token averages over everything before it"),
    "local_window": ("local head", "each token looks at its last few neighbours"),
    "induction": ("induction head", "when a token repeats, it looks at what followed the earlier copy"),
}


def pattern_matrix(kind: str, tokens) -> np.ndarray:
    n = len(tokens)
    W = np.zeros((n, n))
    for q in range(n):
        if kind == "previous_token":
            W[q, max(q - 1, 0)] = 1
        elif kind == "self":
            W[q, q] = 1
        elif kind == "first_token":
            W[q, 0] = 1
        elif kind == "uniform":
            W[q, : q + 1] = 1
        elif kind == "local_window":
            W[q, max(0, q - 2): q + 1] = 1
        elif kind == "induction":
            prev = [i for i in range(q) if tokens[i] == tokens[q] and i + 1 <= q]
            if prev:
                W[q, prev[-1] + 1] = 1
            else:
                W[q, 0] = 1                 # no earlier copy: real induction heads park on the first token
    return W / W.sum(axis=1, keepdims=True)


@block("attention_patterns", "Different attention heads learn different jobs. Shows several head patterns "
       "side by side (previous-token, attention sink, local window, induction ...) and explains each.",
       [P("tokens", "list[str]", ["The", "cat", "sat", ".", "The", "cat", "sat", "."],
          "Tokens the patterns are drawn over (4-12). Repeat a phrase to see the induction stripe."),
        P("patterns", "list[str]", ["previous_token", "first_token", "local_window", "induction"],
          "Which head types to draw (2-6).")],
       {"type": "attention_patterns", "heading": "Attention heads specialise"}, "interpretability")
def attention_patterns(s, p):
    toks, kinds = p["tokens"], p["patterns"]
    n = len(toks)
    cell = min(0.5, 2.0 / n)
    cols = 3 if len(kinds) > 4 else 2 if len(kinds) == 4 else len(kinds)
    panels = []
    for idx, kind in enumerate(kinds):
        W = pattern_matrix(kind, toks)
        col = PALETTE[idx % len(PALETTE)]
        g = VGroup()
        for r in range(n):
            for c in range(n):
                g.add(Rectangle(width=cell, height=cell, stroke_width=0.5, stroke_color=GREY_C, fill_opacity=1,
                                fill_color=lerp_color("#26263A", col, float(W[r, c]))).move_to([c * cell, -r * cell, 0]))
        title = txt(PATTERN_INFO[kind][0], 22, color=col, bold=True).next_to(g, UP, buff=0.15)
        panels.append(VGroup(title, g))
    sheet = VGroup(*panels).arrange_in_grid(rows=-(-len(kinds) // cols), cols=cols, buff=(0.8, 0.5))
    cap_h = 0.9
    s.fit(sheet, h=s.area_h - cap_h)
    sheet.shift(UP * cap_h * 0.3)
    s.play(LaggedStart(*[FadeIn(pn, scale=0.9) for pn in panels], lag_ratio=0.25), run_time=1.8)
    cap = None
    for idx, kind in enumerate(kinds):
        c = txt(f"{PATTERN_INFO[kind][0]}: {PATTERN_INFO[kind][1]}", 26, color=PALETTE[idx % len(PALETTE)])
        if c.width > s.area_w * 0.95:
            c.scale_to_fit_width(s.area_w * 0.95)
        c.move_to(s.area_c + DOWN * (s.area_h / 2 - 0.2))
        if cap is None:
            s.play(FadeIn(c), Indicate(panels[idx], scale_factor=1.06), run_time=0.7)
        else:
            s.play(FadeOut(cap, shift=UP * 0.08), FadeIn(c, shift=UP * 0.08), Indicate(panels[idx], scale_factor=1.06), run_time=0.7)
        cap = c
        s.wait(0.9)


@cross_check("attention_patterns")
def _pat_check(d):
    errs = []
    if not 4 <= len(d["tokens"]) <= 12:
        errs.append("use between 4 and 12 tokens")
    if not 2 <= len(d["patterns"]) <= 6:
        errs.append("use between 2 and 6 patterns")
    bad = [k for k in d["patterns"] if k not in PATTERNS]
    if bad:
        errs.append(f"unknown pattern(s) {bad}; choose from {list(PATTERNS)}")
    if len(set(d["patterns"])) != len(d["patterns"]):
        errs.append("patterns must be distinct")
    return errs
