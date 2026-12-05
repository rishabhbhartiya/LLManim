"""Statistics scene blocks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from manim import (DOWN, GREY_B, GREY_C, LEFT, RIGHT, UP, WHITE, Create, DashedLine, Dot, FadeIn,
                   LaggedStart, Line, Transform, VGroup)
from scipy import stats as st

from llmanim.spec.registry import Param as P
from llmanim.spec.registry import block, check_kind, cross_check, preflight_check
from llmanim.spec.ui import make_axes, txt, bars
from llmanim.stats.dist import (DISTRIBUTIONS, check_params, frozen, generate_sample, is_discrete,
                                pdf_or_pmf, support)
from llmanim.styles.colors import (ATTENTION_COLOR, EMBEDDING_COLOR, FFN_COLOR, HIGHLIGHT_COLOR,
                                   NEGATIVE_COLOR, OUTPUT_COLOR, TOKEN_COLOR)

KINDS = tuple(DISTRIBUTIONS)


# ─────────────────────────────── helpers ──────────────────────────────────────
def _stage(s, x_range, y_range, y_numbers=False, w=0.88, h=0.62, **kw):
    ax = make_axes(x_range, y_range, s.area_w * w, s.area_h * h, y_numbers=y_numbers, **kw)
    ax.move_to(s.area_c + DOWN * s.area_h * 0.07)
    return ax


def _curve(ax, f, lo, hi, color=EMBEDDING_COLOR, width=5):
    return ax.plot(f, x_range=[lo, hi, (hi - lo) / 200], color=color, stroke_width=width, use_smoothing=False)


def _label(ax, text, color=HIGHLIGHT_COLOR, size=26):
    return txt(text, size, color=color).next_to(ax, UP, buff=0.3)


def _fmt(params: dict) -> str:
    return ", ".join(f"{k}={v:g}" for k, v in params.items())


def _grid(lo, hi, n=400):
    return np.linspace(lo, hi, n)


def _hist_bars(ax, counts, edges, color=EMBEDDING_COLOR):
    centers = (edges[:-1] + edges[1:]) / 2
    return bars(ax, centers, counts, width=float(edges[1] - edges[0]) * 0.96, color=color)


# ─────────────────────────────── distribution ─────────────────────────────────
@block("distribution", "A probability distribution. Optionally sweep one parameter to see how the "
       "shape changes, and shade a region to show its probability.",
       [P("kind", "str", doc="Which distribution.", choices=KINDS),
        P("params", "dict", {}, "Parameters, e.g. {mu: 0, sigma: 1}. Defaults: " + "; ".join(
            f"{k}({', '.join(d.params)})" for k, d in DISTRIBUTIONS.items())),
        P("sweep", "dict", None, "{param: 'sigma', values: [0.5, 1, 2]} - animate one parameter."),
        P("shade", "dict", None, "{lo: -1, hi: 1} - shade P(lo <= X <= hi) (omit lo or hi for a tail).")],
       {"type": "distribution", "heading": "The normal distribution", "kind": "normal",
        "params": {"mu": 0, "sigma": 1}, "shade": {"lo": -1, "hi": 1}}, "stats")
def distribution(s, p):
    kind, base = p["kind"], dict(p["params"] or {})
    sw = p["sweep"]
    variants = [{**base, sw["param"]: v} for v in sw["values"]] if sw else [base]
    dists = [frozen(kind, **v) for v in variants]
    q = 0.003 if sw else 0.0005   # a sweep shouldn't be squashed by its heaviest tail
    lo = min(support(d, kind, q)[0] for d in dists)
    hi = max(support(d, kind, q)[1] for d in dists)
    disc = is_discrete(kind)
    xs = np.arange(lo, hi + 1) if disc else _grid(lo, hi)
    ymax = max(float(np.max(pdf_or_pmf(d, kind, xs))) for d in dists) * 1.15
    if disc:
        ax = _stage(s, (lo - 1, hi + 1), (0, ymax), integer=True, label_min=lo)
    else:
        ax = _stage(s, (lo, hi), (0, ymax))

    def full(v):
        return {**DISTRIBUTIONS[kind].params, **v}

    def draw(d, v, shade=None):
        if disc:
            ks = np.arange(lo, hi + 1)
            col = [HIGHLIGHT_COLOR if shade and (shade[0] <= k <= shade[1]) else EMBEDDING_COLOR for k in ks]
            g = VGroup(*[bars(ax, [k], [d.pmf(k)], 0.8, c)[0] for k, c in zip(ks, col)])
            return g
        return _curve(ax, lambda x: d.pdf(x), lo, hi)

    lab = _label(ax, f"{kind}  ({_fmt(full(variants[0]))})")
    s.play(Create(ax), run_time=0.7)
    cur = draw(dists[0], variants[0])
    s.play(Create(cur) if not disc else FadeIn(cur), FadeIn(lab), run_time=1.0)
    for d, v in zip(dists[1:], variants[1:]):
        s.wait(0.4)
        s.play(Transform(cur, draw(d, v)), Transform(lab, _label(ax, f"{kind}  ({_fmt(full(v))})")), run_time=1.3)
    if p["shade"]:
        a = p["shade"].get("lo", -np.inf)
        b = p["shade"].get("hi", np.inf)
        d = dists[-1]
        prob = float(d.cdf(b) - d.cdf(a - (1 if disc else 0) if disc else a))
        if disc:
            s.play(Transform(cur, draw(d, variants[-1], shade=(a, b))), run_time=0.8)
        else:
            area = ax.get_area(cur, x_range=(max(a, lo), min(b, hi)), color=HIGHLIGHT_COLOR, opacity=0.5)
            s.play(FadeIn(area), run_time=0.8)
        ta = "-inf" if not np.isfinite(a) else f"{a:g}"
        tb = "inf" if not np.isfinite(b) else f"{b:g}"
        out = txt(f"P({ta} ≤ X ≤ {tb}) = {prob:.3f}", 30, color=HIGHLIGHT_COLOR).next_to(ax, DOWN, buff=0.5)
        s.play(FadeIn(out, shift=UP * 0.15), run_time=0.5)


@cross_check("distribution")
def _dist_check(d):
    errs = check_params(d["kind"], d.get("params") or {})
    sw = d.get("sweep")
    if sw:
        if not (isinstance(sw.get("param"), str) and isinstance(sw.get("values"), list) and sw["values"]):
            errs.append("'sweep' needs {param: <name>, values: [numbers]}")
        else:
            for v in sw["values"]:
                errs += check_params(d["kind"], {**(d.get("params") or {}), sw["param"]: v})
            errs = list(dict.fromkeys(errs))
    sh = d.get("shade")
    if sh and not all(k in ("lo", "hi") for k in sh):
        errs.append("'shade' may only contain 'lo' and 'hi'")
    return errs


# ─────────────────────────────── clt ──────────────────────────────────────────
@block("clt", "Central limit theorem: histograms of sample means from any source distribution "
       "converge to a bell curve as the sample size n grows.",
       [P("source", "str", "exponential", "Distribution samples are drawn from.", choices=KINDS),
        P("params", "dict", {}, "Parameters of the source distribution."),
        P("n", "list[int]", [1, 2, 5, 30], "Sample sizes to step through."),
        P("samples", "int", 3000, "How many sample means per histogram.", min=200, max=20000),
        P("bins", "int", 32, "Histogram bins.", min=8, max=80),
        P("seed", "int", 0, "Random seed.")],
       {"type": "clt", "heading": "Averages become bell-shaped", "source": "exponential",
        "params": {"rate": 1}, "n": [1, 3, 10, 40]}, "stats")
def clt(s, p):
    kind = p["source"]
    d = frozen(kind, **(p["params"] or {}))
    mu, sd = float(d.mean()), float(d.std())
    rng = np.random.default_rng(p["seed"])
    ns = p["n"]
    means = {n: d.rvs(size=(p["samples"], n), random_state=rng).mean(axis=1) for n in ns}
    slo, shi = support(d, kind, 0.001)

    def span(n):
        """Histogram range for sample size n: wide for n=1, narrowing as n grows."""
        se = sd / np.sqrt(n)
        return max(slo, mu - 3.6 * se), min(max(shi, mu + 3 * sd) if n == 1 else mu + 3.6 * se, mu + 3.6 * se)

    spans = {n: span(n) for n in ns}
    lo = min(v[0] for v in spans.values())
    hi = max(v[1] for v in spans.values())
    dens = {n: np.histogram(means[n], np.linspace(*spans[n], p["bins"] + 1), density=True) for n in ns}
    ymax = max(max(v[0].max() for v in dens.values()), 1.0 / (sd / np.sqrt(max(ns)) * np.sqrt(2 * np.pi))) * 1.2
    ax = _stage(s, (lo, hi), (0, ymax))

    def draw(n):
        d_, edges = dens[n]
        hist = _hist_bars(ax, d_, edges)
        nd = st.norm(mu, sd / np.sqrt(n))
        line = _curve(ax, lambda x: nd.pdf(x), lo, hi, color=HIGHLIGHT_COLOR, width=4)
        lab = _label(ax, f"sample size n = {n}   (means of {p['samples']:,} samples)")
        return hist, line, lab

    note = txt(f"source: {kind}({_fmt({**DISTRIBUTIONS[kind].params, **(p['params'] or {})})})", 22, color=GREY_B)
    note.next_to(ax, DOWN, buff=0.5)
    s.play(Create(ax), FadeIn(note), run_time=0.7)
    hist, line, lab = draw(ns[0])
    s.play(FadeIn(hist), FadeIn(lab), run_time=1.0)
    s.play(Create(line), run_time=0.8)
    for n in ns[1:]:
        s.wait(0.5)
        h2, l2, lab2 = draw(n)
        s.play(Transform(hist, h2), Transform(line, l2), Transform(lab, lab2), run_time=1.6)


@cross_check("clt")
def _clt_check(d):
    errs = check_params(d.get("source", "exponential"), d.get("params") or {})
    if any(n < 1 or n > 1000 for n in d.get("n", [1])):
        errs.append("each sample size in 'n' must be between 1 and 1000")
    return errs


# ─────────────────────────────── histogram ────────────────────────────────────
def _load_csv(path: Path, column):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError("the CSV file is empty")
    header = rows[0]
    try:
        float(header[0] if column is None else header[int(column)] if str(column).isdigit() else "x")
        has_header = False
    except (ValueError, IndexError):
        has_header = True
    body = rows[1:] if has_header else rows
    if column is None:
        idx = 0
    elif str(column).isdigit():
        idx = int(column)
    elif column in header:
        idx = header.index(column)
    else:
        raise ValueError(f"column {column!r} not found; columns are {header}")
    out = []
    for r in body:
        try:
            out.append(float(r[idx]))
        except (ValueError, IndexError):
            continue
    if len(out) < 5:
        raise ValueError("found fewer than 5 numeric values in that column")
    return np.asarray(out)


@block("histogram", "How binning changes the story: the same data with more and more bins. "
       "Data can be inline, a CSV column, or generated from a distribution.",
       [P("data", "list[num]", None, "The values."),
        P("csv", "str", None, "Path to a CSV file (relative to the spec)."),
        P("column", "any", None, "CSV column name or index (default: first column)."),
        P("generate", "dict", None, "{kind: 'normal', params: {...}, n: 500, seed: 0}."),
        P("bins", "list[int]", [3, 8, 20, 50], "Bin counts to step through.")],
       {"type": "histogram", "heading": "Choosing the bin count",
        "generate": {"kind": "normal", "params": {"mu": 50, "sigma": 10}, "n": 400}}, "stats")
def histogram(s, p):
    if p["data"]:
        x = np.asarray(p["data"], dtype=float)
    elif p["csv"]:
        x = _load_csv(s.resolve_path(p["csv"]), p["column"])
    else:
        g = p["generate"]
        x = generate_sample(g["kind"], g.get("params") or {}, g.get("n", 500), g.get("seed", 0))
    lo, hi = float(x.min()), float(x.max())
    pad = (hi - lo) * 0.03 or 1
    lo, hi = lo - pad, hi + pad
    bins = p["bins"]
    ymax = max(np.histogram(x, b, (lo, hi), density=True)[0].max() for b in bins) * 1.15
    ax = _stage(s, (lo, hi), (0, ymax))

    def draw(b):
        dens, edges = np.histogram(x, b, (lo, hi), density=True)
        return (_hist_bars(ax, dens, edges), _label(ax, f"{b} bins   (width {edges[1] - edges[0]:.3g})"))

    note = txt(f"{len(x):,} values   mean = {x.mean():.3g}   std = {x.std():.3g}", 22, color=GREY_B)
    note.next_to(ax, DOWN, buff=0.5)
    s.play(Create(ax), FadeIn(note), run_time=0.7)
    h, lab = draw(bins[0])
    s.play(FadeIn(h), FadeIn(lab), run_time=1.0)
    for b in bins[1:]:
        s.wait(0.4)
        h2, l2 = draw(b)
        s.play(Transform(h, h2), Transform(lab, l2), run_time=1.3)


@cross_check("histogram")
def _hist_check(d):
    srcs = [k for k in ("data", "csv", "generate") if d.get(k)]
    if len(srcs) != 1:
        return ["give exactly one data source: 'data', 'csv' or 'generate'"]
    errs = []
    if d.get("data") is not None and len(d["data"]) < 5:
        errs.append("'data' needs at least 5 values")
    g = d.get("generate")
    if g:
        errs += check_params(g.get("kind", ""), g.get("params") or {})
        if not 5 <= g.get("n", 500) <= 100000:
            errs.append("generate.n must be between 5 and 100000")
    if any(b < 2 or b > 200 for b in d.get("bins", [])):
        errs.append("each bin count must be between 2 and 200")
    return errs


@preflight_check("histogram")
def _hist_pre(d, base_dir):
    if not d.get("csv"):
        return []
    path = Path(d["csv"])
    path = path if path.is_absolute() else Path(base_dir) / path
    if not path.exists():
        return [f"CSV file not found: {path}"]
    try:
        _load_csv(path, d.get("column"))
    except Exception as exc:  # noqa: BLE001
        return [str(exc)]
    return []


# ─────────────────────────────── regression ───────────────────────────────────
@block("regression", "A scatter plot where the best-fit line is found by least squares, with "
       "residuals drawn and R² reported.",
       [P("x", "list[num]", None, "x values."), P("y", "list[num]", None, "y values."),
        P("generate", "dict", None, "{n: 40, slope: 2, intercept: 1, noise: 2, seed: 0}."),
        P("residuals", "bool", True, "Draw the residual segments."),
        P("x_label", "str", None, "X axis label."), P("y_label", "str", None, "Y axis label.")],
       {"type": "regression", "heading": "Least-squares fit",
        "generate": {"n": 30, "slope": 1.5, "intercept": 2, "noise": 2}}, "stats")
def regression(s, p):
    if p["x"]:
        x, y = np.asarray(p["x"], float), np.asarray(p["y"], float)
    else:
        g = p["generate"]
        rng = np.random.default_rng(g.get("seed", 0))
        n = g.get("n", 40)
        x = np.sort(rng.uniform(0, 10, n))
        y = g.get("intercept", 0) + g.get("slope", 1) * x + rng.normal(0, g.get("noise", 1), n)
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    r2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    px, py = (x.max() - x.min()) * 0.06 or 1, (y.max() - y.min()) * 0.1 or 1
    x0, x1, y0, y1 = x.min() - px, x.max() + px, y.min() - py, y.max() + py
    ax = make_axes((x0, x1), (y0, y1), s.area_w * 0.8, s.area_h * 0.66, y_numbers=True)
    ax.move_to(s.area_c + DOWN * s.area_h * 0.08)
    ax.x_axis.x_min, ax.y_axis.x_min  # noqa: B018 (axes already positioned)
    dots = VGroup(*[Dot(ax.c2p(a_, b_), radius=0.07, color=EMBEDDING_COLOR) for a_, b_ in zip(x, y)])
    parts = []
    if p["x_label"]:
        parts.append(txt(p["x_label"], 22, color=GREY_B).next_to(ax.x_axis, DOWN, buff=0.55))
    if p["y_label"]:
        parts.append(txt(p["y_label"], 22, color=GREY_B).next_to(ax.y_axis, UP, buff=0.2))
    s.play(Create(ax), *[FadeIn(m) for m in parts], run_time=0.7)
    s.play(LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.03), run_time=1.2)
    xa, xb = x.min() - px / 2, x.max() + px / 2
    flat = Line(ax.c2p(xa, y.mean()), ax.c2p(xb, y.mean()), color=HIGHLIGHT_COLOR, stroke_width=5)
    fit = Line(ax.c2p(xa, a + b * xa), ax.c2p(xb, a + b * xb), color=HIGHLIGHT_COLOR, stroke_width=5)
    s.play(Create(flat), run_time=0.6)
    s.wait(0.3)
    s.play(Transform(flat, fit), run_time=2.0)
    if p["residuals"] and len(x) <= 80:
        res = VGroup(*[DashedLine(ax.c2p(a_, b_), ax.c2p(a_, yh), color=NEGATIVE_COLOR, stroke_width=2.5, dash_length=0.06)
                       for a_, b_, yh in zip(x, y, yhat)])
        s.play(LaggedStart(*[Create(r) for r in res], lag_ratio=0.03), run_time=1.2)
    eq = txt(f"y = {b:.2f}x {'+' if a >= 0 else '-'} {abs(a):.2f}     R² = {r2:.3f}", 30, color=HIGHLIGHT_COLOR)
    eq.next_to(ax, UP, buff=0.3)
    s.play(FadeIn(eq, shift=UP * 0.15), run_time=0.5)


@cross_check("regression")
def _reg_check(d):
    has_xy = d.get("x") is not None or d.get("y") is not None
    if has_xy == bool(d.get("generate")):
        return ["give either 'x' and 'y', or 'generate' (not both)"]
    if has_xy:
        if d.get("x") is None or d.get("y") is None or len(d["x"]) != len(d["y"]):
            return ["'x' and 'y' must both be given and have the same length"]
        if not 3 <= len(d["x"]) <= 300:
            return ["use between 3 and 300 points"]
        if len(set(d["x"])) < 2:
            return ["'x' needs at least two different values"]
    return []


# ─────────────────────────────── hypothesis test ──────────────────────────────
@block("hypothesis_test", "A hypothesis test on a z or t statistic: the null distribution, the "
       "rejection region, the observed statistic, and the p-value.",
       [P("statistic", "num", doc="The observed test statistic."),
        P("test", "str", "z", "Reference distribution.", choices=("z", "t")),
        P("df", "num", 10, "Degrees of freedom (t test only).", min=1),
        P("alpha", "num", 0.05, "Significance level.", min=0.0001, max=0.5),
        P("tail", "str", "two", "Alternative hypothesis.", choices=("two", "left", "right"))],
       {"type": "hypothesis_test", "heading": "Is the result significant?", "statistic": 2.3,
        "test": "z", "alpha": 0.05, "tail": "two"}, "stats")
def hypothesis_test(s, p):
    z, a, tail = float(p["statistic"]), float(p["alpha"]), p["tail"]
    d = st.norm() if p["test"] == "z" else st.t(p["df"])
    if tail == "two":
        crit_lo, crit_hi = d.ppf(a / 2), d.ppf(1 - a / 2)
        pval = 2 * d.sf(abs(z))
    elif tail == "right":
        crit_lo, crit_hi = None, d.ppf(1 - a)
        pval = d.sf(z)
    else:
        crit_lo, crit_hi = d.ppf(a), None
        pval = d.cdf(z)
    R = max(4.2, abs(z) + 1.0)
    lo, hi = -R, R
    ax = _stage(s, (lo, hi), (0, float(d.pdf(0)) * 1.2))
    curve = _curve(ax, lambda x: d.pdf(x), lo, hi)
    name = "z" if p["test"] == "z" else f"t({p['df']:g})"
    s.play(Create(ax), run_time=0.6)
    s.play(Create(curve), FadeIn(_label(ax, f"null distribution ({name})", color=GREY_B)), run_time=1.0)
    regions = VGroup()
    if crit_lo is not None:
        regions.add(ax.get_area(curve, x_range=(lo, crit_lo), color=OUTPUT_COLOR, opacity=0.5))
    if crit_hi is not None:
        regions.add(ax.get_area(curve, x_range=(crit_hi, hi), color=OUTPUT_COLOR, opacity=0.5))
    leg = txt(f"red = rejection region (α = {a:g})", 22, color=OUTPUT_COLOR).next_to(ax, DOWN, buff=0.45)
    s.play(FadeIn(regions), FadeIn(leg), run_time=0.9)
    mark = DashedLine(ax.c2p(z, 0), ax.c2p(z, float(d.pdf(0)) * 0.95), color=HIGHLIGHT_COLOR, stroke_width=4)
    mlab = txt(f"observed = {z:g}", 24, color=HIGHLIGHT_COLOR).next_to(mark, UP, buff=0.1)
    s.play(Create(mark), FadeIn(mlab), run_time=0.8)
    pa = VGroup()
    if tail in ("two", "right") and tail != "left":
        right_edge = abs(z) if tail == "two" else z
        pa.add(ax.get_area(curve, x_range=(right_edge, hi), color=HIGHLIGHT_COLOR, opacity=0.55))
    if tail in ("two", "left"):
        left_edge = -abs(z) if tail == "two" else z
        pa.add(ax.get_area(curve, x_range=(lo, left_edge), color=HIGHLIGHT_COLOR, opacity=0.55))
    s.play(FadeIn(pa), run_time=0.8)
    verdict = "reject H₀" if pval < a else "fail to reject H₀"
    out = txt(f"p = {pval:.4f} {'<' if pval < a else '≥'} α = {a:g}   →   {verdict}", 30,
              color=OUTPUT_COLOR if pval < a else TOKEN_COLOR)
    out.next_to(leg, DOWN, buff=0.3)
    s.play(FadeIn(out, shift=UP * 0.15), run_time=0.6)


# ─────────────────────────────── confidence interval ──────────────────────────
@block("confidence_interval", "What '95% confident' really means: draw many samples, build an "
       "interval from each, and watch how often the true mean is captured.",
       [P("mu", "num", 0, "True population mean."), P("sd", "num", 1, "Population standard deviation.", min=0.0001),
        P("n", "int", 25, "Sample size.", min=3, max=1000),
        P("level", "num", 0.95, "Confidence level.", min=0.5, max=0.999),
        P("repeats", "int", 30, "How many intervals to draw.", min=5, max=80),
        P("seed", "int", 3, "Random seed.")],
       {"type": "confidence_interval", "heading": "Confidence intervals", "mu": 50, "sd": 10, "n": 25,
        "level": 0.9, "repeats": 30}, "stats")
def confidence_interval(s, p):
    mu, sd, n, lvl, R = p["mu"], p["sd"], p["n"], p["level"], p["repeats"]
    rng = np.random.default_rng(p["seed"])
    se = sd / np.sqrt(n)
    lo, hi = mu - 3.6 * se, mu + 3.6 * se
    ax = _stage(s, (lo, hi), (0, R + 2.2), w=0.88, h=0.66)
    ax.y_axis.set_opacity(0)
    s.play(Create(ax), run_time=0.6)
    tl = DashedLine(ax.c2p(mu, 0), ax.c2p(mu, R + 1.6), color=WHITE, stroke_width=3)
    tlab = txt(f"true mean = {mu:g}", 22).next_to(tl, UP, buff=0.1)
    s.play(Create(tl), FadeIn(tlab), run_time=0.6)
    tcrit = st.t.ppf((1 + lvl) / 2, n - 1)
    items, hits = [], 0
    for r in range(1, R + 1):
        x = rng.normal(mu, sd, n)
        m, sx = x.mean(), x.std(ddof=1)
        half = tcrit * sx / np.sqrt(n)
        ok = (m - half) <= mu <= (m + half)
        hits += ok
        col = TOKEN_COLOR if ok else OUTPUT_COLOR
        seg = VGroup(Line(ax.c2p(m - half, r), ax.c2p(m + half, r), color=col, stroke_width=4),
                     Dot(ax.c2p(m, r), radius=0.05, color=col))
        items.append(seg)
    for seg in items[:5]:
        s.play(Create(seg), run_time=0.4)
    s.play(LaggedStart(*[Create(seg) for seg in items[5:]], lag_ratio=0.12), run_time=max(1.5, 0.12 * (R - 5)))
    out = txt(f"{hits} of {R} intervals contain the true mean   (target {lvl:.0%})", 28, color=HIGHLIGHT_COLOR)
    out.next_to(ax, DOWN, buff=0.5)
    s.play(FadeIn(out, shift=UP * 0.15), run_time=0.6)


# ─────────────────────────────── bayes ────────────────────────────────────────
@block("bayes_update", "Bayesian updating of a coin's heads-probability: a Beta prior sharpens "
       "into a posterior as flips arrive.",
       [P("prior", "dict", {"a": 1, "b": 1}, "Beta prior {a, b}."),
        P("observations", "list[int]", None, "Flips: 1 = heads, 0 = tails."),
        P("generate", "dict", None, "{n: 20, p: 0.7, seed: 1} - simulate flips of a biased coin.")],
       {"type": "bayes_update", "heading": "Learning a coin's bias",
        "generate": {"n": 20, "p": 0.7, "seed": 2}}, "stats")
def bayes_update(s, p):
    a0, b0 = p["prior"].get("a", 1), p["prior"].get("b", 1)
    true_p = None
    if p["observations"]:
        obs = list(p["observations"])
    else:
        g = p["generate"]
        true_p = g.get("p", 0.7)
        obs = list(np.random.default_rng(g.get("seed", 0)).random(g.get("n", 20)) < true_p)
        obs = [int(o) for o in obs]
    N = len(obs)
    cps = sorted(set([0] + [int(round(i)) for i in np.linspace(0, N, min(N, 9) + 1)] + [N]))
    xs = np.linspace(0.001, 0.999, 300)

    def post(k):
        h = sum(obs[:k])
        return h, k - h, st.beta(a0 + h, b0 + k - h)

    ymax = max(post(k)[2].pdf(xs).max() for k in cps) * 1.12
    ax = _stage(s, (0, 1), (0, ymax))

    def draw(k):
        h, t, d = post(k)
        name = "prior" if k == 0 else f"after {k} flips: {h} heads, {t} tails"
        c = _curve(ax, lambda x: d.pdf(x), 0.001, 0.999)
        lab = _label(ax, f"{name}   (mean = {d.mean():.2f})")
        return c, lab

    s.play(Create(ax), run_time=0.6)
    cur, lab = draw(0)
    s.play(Create(cur), FadeIn(lab), run_time=1.0)
    if true_p is not None:
        tl = DashedLine(ax.c2p(true_p, 0), ax.c2p(true_p, ymax * 0.92), color=WHITE, stroke_width=3)
        s.play(Create(tl), FadeIn(txt(f"true p = {true_p:g}", 22).next_to(tl, UP, buff=0.1)), run_time=0.6)
    for k in cps[1:]:
        c2, l2 = draw(k)
        s.wait(0.3)
        s.play(Transform(cur, c2), Transform(lab, l2), run_time=1.3)


@cross_check("bayes_update")
def _bayes_check(d):
    errs = []
    pr = d.get("prior") or {}
    if not all(isinstance(pr.get(k, 1), (int, float)) and pr.get(k, 1) > 0 for k in ("a", "b")):
        errs.append("'prior' needs positive numbers a and b")
    if bool(d.get("observations")) == bool(d.get("generate")):
        errs.append("give either 'observations' or 'generate' (not both)")
    if d.get("observations"):
        if any(o not in (0, 1) for o in d["observations"]):
            errs.append("'observations' may only contain 0 and 1")
        if not 1 <= len(d["observations"]) <= 500:
            errs.append("use between 1 and 500 observations")
    g = d.get("generate")
    if g and not (0 < g.get("p", 0.7) < 1 and 1 <= g.get("n", 20) <= 500):
        errs.append("generate needs 0 < p < 1 and 1 <= n <= 500")
    return errs
