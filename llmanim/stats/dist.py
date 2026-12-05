"""
Distribution registry used by the ``distribution``, ``clt``, ``histogram`` ... blocks.

Each distribution has named, validated parameters with defaults, e.g.::

    frozen("normal", mu=0, sigma=2)
    frozen("binomial", n=20, p=0.3)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Tuple

import numpy as np
from scipy import stats as st


@dataclass(frozen=True)
class DistSpec:
    name: str
    discrete: bool
    params: Dict[str, float]            # parameter name -> default
    build: Callable[..., Any]           # (**params) -> scipy frozen distribution
    doc: str = ""
    positive: Dict[str, float] = field(default_factory=dict)  # name -> exclusive lower bound


DISTRIBUTIONS: Dict[str, DistSpec] = {
    d.name: d
    for d in [
        DistSpec("normal", False, {"mu": 0.0, "sigma": 1.0},
                 lambda mu, sigma: st.norm(mu, sigma), "Gaussian", {"sigma": 0}),
        DistSpec("t", False, {"df": 5.0},
                 lambda df: st.t(df), "Student's t", {"df": 0}),
        DistSpec("chi2", False, {"df": 3.0},
                 lambda df: st.chi2(df), "Chi-squared", {"df": 0}),
        DistSpec("exponential", False, {"rate": 1.0},
                 lambda rate: st.expon(scale=1.0 / rate), "Exponential", {"rate": 0}),
        DistSpec("uniform", False, {"a": 0.0, "b": 1.0},
                 lambda a, b: st.uniform(a, b - a), "Uniform on [a, b]"),
        DistSpec("beta", False, {"a": 2.0, "b": 2.0},
                 lambda a, b: st.beta(a, b), "Beta", {"a": 0, "b": 0}),
        DistSpec("gamma", False, {"k": 2.0, "theta": 1.0},
                 lambda k, theta: st.gamma(k, scale=theta), "Gamma", {"k": 0, "theta": 0}),
        DistSpec("binomial", True, {"n": 10.0, "p": 0.5},
                 lambda n, p: st.binom(int(n), p), "Binomial", {}),
        DistSpec("poisson", True, {"mu": 4.0},
                 lambda mu: st.poisson(mu), "Poisson", {"mu": 0}),
    ]
}


def check_params(kind: str, params: dict) -> list:
    """Return a list of human-readable problems (empty if the params are valid)."""
    if kind not in DISTRIBUTIONS:
        return [f"unknown distribution '{kind}' (choose from {', '.join(DISTRIBUTIONS)})"]
    spec = DISTRIBUTIONS[kind]
    errs = []
    for k, v in (params or {}).items():
        if k not in spec.params:
            errs.append(f"'{kind}' has no parameter '{k}' (allowed: {', '.join(spec.params)})")
        elif not isinstance(v, (int, float)) or isinstance(v, bool):
            errs.append(f"parameter '{k}' must be a number")
        elif k in spec.positive and v <= spec.positive[k]:
            errs.append(f"parameter '{k}' must be > {spec.positive[k]}")
    merged = {**spec.params, **(params or {})}
    if kind == "uniform" and merged["b"] <= merged["a"]:
        errs.append("uniform needs b > a")
    if kind == "binomial":
        if not (0 <= merged["p"] <= 1):
            errs.append("binomial p must be between 0 and 1")
        if merged["n"] < 1:
            errs.append("binomial n must be >= 1")
    return errs


def frozen(kind: str, **params):
    errs = check_params(kind, params)
    if errs:
        raise ValueError("; ".join(errs))
    spec = DISTRIBUTIONS[kind]
    return spec.build(**{**spec.params, **params})


def is_discrete(kind: str) -> bool:
    return DISTRIBUTIONS[kind].discrete


def support(dist, kind: str, q: float = 0.0005) -> Tuple[float, float]:
    """A finite x-range that holds essentially all of the probability mass."""
    lo, hi = float(dist.ppf(q)), float(dist.ppf(1 - q))
    if is_discrete(kind):
        lo, hi = np.floor(lo), np.ceil(hi)
    if hi - lo < 1e-9:
        hi = lo + 1
    return lo, hi


def pdf_or_pmf(dist, kind: str, x):
    return dist.pmf(x) if is_discrete(kind) else dist.pdf(x)


def best_step(span: float, target: int = 6) -> float:
    """A 'nice' tick step (1, 2, 2.5, 5 x 10^k) giving about *target* ticks."""
    raw = span / max(target, 1)
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return float(m * mag)
    return float(10 * mag)


def generate_sample(kind: str, params: dict, n: int, seed: int | None = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = frozen(kind, **(params or {}))
    return np.asarray(d.rvs(size=int(n), random_state=rng), dtype=float)
