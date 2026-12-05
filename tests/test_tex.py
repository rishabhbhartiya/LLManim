"""Tests for the no-LaTeX fallback (llmanim.base.tex)."""
import pytest

from llmanim import latex_to_unicode, set_latex_mode, is_fallback_active


@pytest.mark.parametrize(
    "tex, expected",
    [
        (r"\times", "×"),
        (r"-\infty", "-∞"),
        (r"W_2+b_2", "W₂+b₂"),
        (r"x^2", "x²"),
        (r"QK^T", "QKᵀ"),
        (r"\gamma \hat{x} + \beta", "γ x̂ + β"),
        (r"\text{softmax}(x)", "softmax(x)"),
        (r"\sqrt{d_k}", "√dₖ"),
        (r"\frac{a}{b}", "a/b"),
        (r"\frac{x_i - \mu}{\sigma + \varepsilon}", "(xᵢ - μ)/(σ + ε)"),
        (r"\sigma\!\left(x\right)", "σ(x)"),
        (r"\mathbf{X}", "X"),
        (r"d_{ff}", "d_ff"),          # no Unicode subscript for f -> readable fallback
        (r"\ldots", "…"),
    ],
)
def test_latex_to_unicode(tex, expected):
    assert latex_to_unicode(tex) == expected


def test_manim_special_markers_are_removed():
    s = r"\special{dvisvgm:raw <g id='unique000'>}x+1\special{dvisvgm:raw </g>}"
    assert latex_to_unicode(s) == "x+1"


def test_unknown_command_is_kept_readable():
    assert "mystery" in latex_to_unicode(r"\mystery{x}")


def test_every_formula_in_the_library_converts_without_error():
    """Guard: converting any MathTex literal used by the library must not raise."""
    import ast
    import pathlib

    import llmanim

    root = pathlib.Path(llmanim.__file__).parent
    count = 0
    for f in root.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "MathTex":
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        assert isinstance(latex_to_unicode(a.value), str)
                        count += 1
    assert count > 10


def test_mode_switching():
    try:
        assert set_latex_mode("off") is True and is_fallback_active()
        set_latex_mode("auto")
    finally:
        set_latex_mode("auto")
    with pytest.raises(ValueError):
        set_latex_mode("sometimes")


def test_mathtex_renders_and_keeps_color(latex_off):
    from manim import RED, MathTex

    m = MathTex(r"\frac{QK^T}{\sqrt{d_k}}", color=RED)
    assert len(m.submobjects) >= 1
    assert m.width > 0 and m.height > 0
    assert m.get_fill_color().to_hex().upper() == RED.to_hex().upper()


def test_decimal_number_and_brace_label_render(latex_off):
    from manim import DOWN, Brace, DecimalNumber, Rectangle

    n = DecimalNumber(3.14159, num_decimal_places=2)
    assert n.width > 0
    r = Rectangle()
    label = Brace(r, DOWN).get_tex(r"d_{model}")
    assert label.width > 0


def test_library_components_build_without_latex(latex_off):
    """A component that uses MathTex internally must construct in fallback mode."""
    from llmanim.base.shapes import MathLabel

    assert MathLabel(r"\sum_j w_j = 1.0").width > 0
