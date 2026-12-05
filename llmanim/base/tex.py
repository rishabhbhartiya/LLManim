"""
llmanim.base.tex
================

Optional **no-LaTeX mode**.

Manim renders ``MathTex`` / ``Tex`` (and everything built on them:
``DecimalNumber``, ``Integer``, ``BarChart`` labels, ``Brace.get_tex`` ...)
by compiling LaTeX, which is the single biggest installation hurdle.

This module lets LLManim work *without* a LaTeX installation. When enabled, the
single function Manim uses to turn a TeX string into an SVG file is replaced by
one that

1. converts the (common subset of) LaTeX to Unicode, e.g.
   ``\\frac{QK^T}{\\sqrt{d_k}}`` -> ``(QKᵀ)/√(dₖ)``, and
2. typesets that with Pango (the same engine behind ``manim.Text``).

Because the swap happens at the lowest level, no call site changes and all
Manim classes that depend on MathTex keep working.

Modes (environment variable ``LLMANIM_LATEX``)
----------------------------------------------
``auto`` (default)  use LaTeX if ``latex`` + ``dvisvgm`` are installed,
                    otherwise fall back automatically
``on``              never fall back (Manim raises if LaTeX is missing)
``off``             always use the fallback, even if LaTeX is installed

You can also switch at runtime::

    import llmanim
    llmanim.set_latex_mode("off")
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger("llmanim")

__all__ = [
    "latex_available",
    "latex_to_unicode",
    "set_latex_mode",
    "get_latex_mode",
    "is_fallback_active",
]

# ─────────────────────────────────────────────
# LaTeX -> Unicode converter
# ─────────────────────────────────────────────

_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ",
    "phi": "φ", "varphi": "ϕ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}

_SYMBOLS = {
    "times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓",
    "oplus": "⊕", "otimes": "⊗", "odot": "⊙", "circ": "∘",
    "infty": "∞", "sum": "∑", "prod": "∏", "int": "∫",
    "in": "∈", "notin": "∉", "subset": "⊂", "cup": "∪", "cap": "∩",
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "sim": "∼", "equiv": "≡", "propto": "∝",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "Rightarrow": "⇒",
    "leftrightarrow": "↔", "mapsto": "↦",
    "ldots": "…", "dots": "…", "cdots": "⋯", "vdots": "⋮", "ddots": "⋱",
    "partial": "∂", "nabla": "∇", "forall": "∀", "exists": "∃",
    "top": "ᵀ", "dagger": "†", "prime": "′", "langle": "⟨", "rangle": "⟩",
    "star": "⋆", "ast": "∗", "mid": "|", "vert": "|", "Vert": "‖",
    "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉",
}

# operator names printed upright
_FUNCS = {"sin", "cos", "tan", "exp", "log", "ln", "max", "min", "arg",
          "argmax", "argmin", "det", "lim", "sup", "inf", "mod"}

# commands that just wrap their argument (formatting is dropped)
_WRAPPERS = {"text", "mathrm", "mathbf", "mathit", "mathbb", "mathcal",
             "mathsf", "mathtt", "textbf", "textit", "operatorname",
             "boldsymbol", "bm", "underline", "overline", "displaystyle",
             "textstyle", "mbox", "hbox"}

# commands that are removed entirely
_DROP = {"left", "right", "big", "Big", "bigg", "Bigg", "bigl", "bigr",
         "Bigl", "Bigr", "limits", "nolimits", "nonumber", "label"}

_SPACES = {",": " ", ";": " ", ":": " ", ">": " ", "!": "", " ": " ",
           "quad": "  ", "qquad": "    "}

_COMBINING = {"hat": "\u0302", "bar": "\u0304", "tilde": "\u0303",
              "vec": "\u20d7", "dot": "\u0307", "ddot": "\u0308",
              "widehat": "\u0302", "widetilde": "\u0303"}

_SUB = str.maketrans(
    "0123456789+-=()aehijklmnoprstuvx",
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ",
)
_SUP = str.maketrans(
    "0123456789+-=()ni",
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ",
)
_SUP_EXTRA = {"T": "ᵀ", "O": "ᴼ", "*": "*", "'": "′"}


def _script(text: str, kind: str) -> str:
    """Return a sub/superscript, in Unicode when possible, else ``_x``/``^x``."""
    table = _SUB if kind == "_" else _SUP
    out = []
    for ch in text:
        if kind == "^" and ch in _SUP_EXTRA:
            out.append(_SUP_EXTRA[ch])
            continue
        mapped = ch.translate(table)
        if mapped == ch and ch not in "()+-=" and not ch.isdigit():
            # cannot be expressed as a Unicode script character
            return kind + (text if (text.isascii() and text.isalnum()) else f"({text})")
        out.append(mapped)
    return "".join(out)


class _Parser:
    """Tiny recursive-descent converter for the LaTeX subset used in LLM maths."""

    def __init__(self, src: str):
        self.s = src
        self.i = 0

    # -- helpers -----------------------------------------------------------
    def _peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def _group(self) -> str:
        """Read one argument: ``{...}`` (converted) or a single token."""
        while self._peek() == " ":
            self.i += 1
        if self._peek() == "{":
            self.i += 1
            depth, start = 1, self.i
            while self.i < len(self.s) and depth:
                c = self.s[self.i]
                depth += (c == "{") - (c == "}")
                self.i += 1
            return _Parser(self.s[start:self.i - 1]).parse()
        if self._peek() == "\\":
            return self._command()
        ch = self._peek()
        self.i += 1 if ch else 0
        return ch

    def _command(self) -> str:
        self.i += 1  # skip the backslash
        if self.i >= len(self.s):
            return ""
        c = self.s[self.i]
        if not c.isalpha():  # \, \; \! \\ \{ ...
            self.i += 1
            if c == "\\":
                return "\n"
            if c in _SPACES:
                return _SPACES[c]
            return c  # \{ \} \% \_ ...
        start = self.i
        while self.i < len(self.s) and self.s[self.i].isalpha():
            self.i += 1
        name = self.s[start:self.i]

        if name in _GREEK:
            return _GREEK[name]
        if name in _SYMBOLS:
            return _SYMBOLS[name]
        if name in _SPACES:
            return _SPACES[name]
        if name in _DROP:
            return ""
        if name in _FUNCS:
            return name
        if name in _WRAPPERS:
            return self._group()
        if name in _COMBINING:
            base = self._group()
            return (base[:1] + _COMBINING[name] + base[1:]) if base else ""
        if name == "frac" or name == "dfrac" or name == "tfrac":
            a, b = self._group(), self._group()
            return f"{_paren(a)}/{_paren(b)}"
        if name == "sqrt":
            return "√" + _paren(self._group())
        if name == "binom":
            a, b = self._group(), self._group()
            return f"C({a},{b})"
        # unknown command: keep its name so something readable remains
        return name

    # -- main --------------------------------------------------------------
    def parse(self) -> str:
        out: list[str] = []
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == "\\":
                out.append(self._command())
            elif c in "_^":
                self.i += 1
                arg = self._group()
                out.append(_script(arg, c))
            elif c in "{}":
                self.i += 1
            elif c == "&":
                self.i += 1
                out.append(" ")
            elif c == "~":
                self.i += 1
                out.append(" ")
            else:
                out.append(c)
                self.i += 1
        return "".join(out)


def _paren(s: str) -> str:
    """Wrap in parentheses unless *s* is already a single 'atom'."""
    if len(s) <= 1 or (s.startswith("(") and s.endswith(")") and s.count("(") == 1):
        return s
    if s.replace("_", "").replace(".", "").isalnum():
        return s
    return f"({s})"


_SPECIAL_RE = re.compile(r"\\special\{[^}]*\}")


def latex_to_unicode(tex: str) -> str:
    r"""
    Convert a LaTeX math string to a readable Unicode approximation.

    >>> latex_to_unicode(r"\frac{QK^T}{\sqrt{d_k}}")
    '(QKᵀ)/√dₖ'
    >>> latex_to_unicode(r"\gamma \hat{x} + \beta")
    'γ x̂ + β'
    """
    # Manim wraps MathTex parts in \special{dvisvgm:raw ...} markers; drop them.
    tex = _SPECIAL_RE.sub("", tex)
    return _Parser(tex.strip()).parse().strip()


# ─────────────────────────────────────────────
# LaTeX detection
# ─────────────────────────────────────────────

_latex_ok: Optional[bool] = None


def latex_available(refresh: bool = False) -> bool:
    """True if both ``latex`` and ``dvisvgm`` (what Manim needs) are on PATH."""
    global _latex_ok
    if _latex_ok is None or refresh:
        _latex_ok = bool(shutil.which("latex") and shutil.which("dvisvgm"))
    return _latex_ok


# ─────────────────────────────────────────────
# Manim patch
# ─────────────────────────────────────────────

_original_fn: Optional[Callable] = None
_mode: str = "auto"
_fallback_active: bool = False


_GROUP_ID_RE = re.compile(r"<g id='([^']+)'>")
_FILL_RE = re.compile(r"""\sfill(?:-opacity)?=(?:"[^"]*"|'[^']*')""")


def _postprocess_svg(svg_path: Path, ids: list, tag: str) -> Path:
    """
    Make a Pango SVG look like what dvisvgm would have produced for LaTeX:

    * drop the explicit ``fill`` Pango bakes in (white), so Manim's own
      ``color=`` / ``set_color`` apply exactly as they do for real MathTex;
    * wrap the glyphs in the ``<g id='uniqueNNN'>`` group Manim (>=0.19) uses to
      locate the parts of a ``MathTex``. We wrap everything in the first id (plus
      empty groups for further ids): colouring/indexing the *whole* formula works;
      per-substring colouring (``set_color_by_tex``) is a documented limitation.
    """
    import hashlib

    from manim import config

    svg = Path(svg_path).read_text(encoding="utf-8")
    svg = _FILL_RE.sub("", svg)
    m = re.search(r"<svg[^>]*>", svg)
    end = svg.rfind("</svg>")
    if ids and m and end != -1:
        first, rest = ids[0], ids[1:]
        svg = (
            svg[: m.end()]
            + f"<g id='{first}'>"
            + svg[m.end():end]
            + "</g>"
            + "".join(f"<g id='{i}'></g>" for i in rest)
            + svg[end:]
        )
    out_dir = Path(config.get_dir("tex_dir"))
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1((tag + str(svg_path)).encode()).hexdigest()[:16]
    out = out_dir / f"llmanim_nolatex_{digest}.svg"
    if not out.exists():
        out.write_text(svg, encoding="utf-8")
    return out


def _fallback_tex_to_svg_file(expression, environment=None, tex_template=None):
    """Drop-in replacement for ``manim.utils.tex_file_writing.tex_to_svg_file``."""
    from manim import Text  # local import: keeps ``import llmanim`` light

    expression = str(expression)
    ids = _GROUP_ID_RE.findall(expression)
    text = latex_to_unicode(expression) or " "
    font = os.environ.get("LLMANIM_MATH_FONT", "")
    # Text() writes (and caches) an SVG via Pango; we only need its file path.
    mob = Text(text, font=font) if font else Text(text)
    path = getattr(mob, "file_name", None) or getattr(mob, "svg_file", None)
    if path is None:  # pragma: no cover - defensive, depends on manim internals
        raise RuntimeError(
            "llmanim no-LaTeX mode: cannot locate Pango SVG for text; "
            "please install LaTeX or report this at the LLManim issue tracker."
        )
    return _postprocess_svg(Path(path), ids, expression)


def _tex_module():
    import manim.mobject.text.tex_mobject as tm

    return tm


def _activate_fallback() -> None:
    global _original_fn, _fallback_active
    tm = _tex_module()
    if _original_fn is None:
        _original_fn = tm.tex_to_svg_file
    tm.tex_to_svg_file = _fallback_tex_to_svg_file
    _fallback_active = True


def _deactivate_fallback() -> None:
    global _fallback_active
    if _original_fn is not None:
        _tex_module().tex_to_svg_file = _original_fn
    _fallback_active = False


def set_latex_mode(mode: str = "auto") -> bool:
    """
    Choose how math is rendered. Returns True if the fallback is now active.

    ``"auto"`` use LaTeX when installed, else fallback;
    ``"on"`` require LaTeX; ``"off"`` always use the fallback.
    """
    global _mode
    mode = mode.lower().strip()
    if mode not in {"auto", "on", "off"}:
        raise ValueError("mode must be 'auto', 'on' or 'off'")
    _mode = mode
    use_fallback = mode == "off" or (mode == "auto" and not latex_available())
    if use_fallback:
        if not _fallback_active:
            logger.debug(
                "llmanim: LaTeX not used (%s) - rendering math with Pango/Unicode. "
                "Install LaTeX + dvisvgm for full typesetting.",
                "forced off" if mode == "off" else "not found",
            )
        _activate_fallback()
    else:
        _deactivate_fallback()
    return _fallback_active


def get_latex_mode() -> str:
    return _mode


def is_fallback_active() -> bool:
    return _fallback_active


def configure_from_env() -> None:
    """Called once from ``llmanim/__init__``."""
    set_latex_mode(os.environ.get("LLMANIM_LATEX", "auto"))
