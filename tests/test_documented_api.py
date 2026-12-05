"""Guard against docs drift: every name the README documents must exist."""
import importlib

import pytest

DOCUMENTED = {
    "llmanim.base.shapes": [
        "MatrixBox", "VectorBar", "TokenBox", "LabeledBlock", "SoftmaxCurve",
        "MathLabel", "ConnectionLine",
    ],
    "llmanim.base.animations": [
        "flow_through", "matrix_multiply_anim", "highlight_sequence",
        "attention_flow", "data_flow_arrow", "equation_reveal", "pulse_glow",
        "zoom_into", "forward_pass_pulse",
    ],
    "llmanim.base.utils": [
        "softmax", "scaled_dot_product", "causal_mask", "sinusoidal_pe",
        "make_attention_weights", "make_token_sequence", "value_to_color",
        "attention_palette", "apply_dark_theme",
    ],
    "llmanim.tokenization.token_box": [
        "TokenRow", "TokenBox", "SpecialTokenBox", "BPEStepDisplay",
        "VocabTable", "ContextWindowBar",
    ],
    "llmanim.styles.colors": [
        "TOKEN_COLOR", "EMBEDDING_COLOR", "ATTENTION_COLOR", "FFN_COLOR",
        "NORM_COLOR", "OUTPUT_COLOR", "QUERY_COLOR", "KEY_COLOR", "VALUE_COLOR",
        "HIGHLIGHT_COLOR", "DIM_COLOR",
    ],
}

METHODS = {
    ("llmanim.base.shapes", "MatrixBox"): ["highlight_row", "highlight_col", "fill_anim"],
    ("llmanim.base.shapes", "VectorBar"): ["pulse", "highlight_dim", "add_value_labels"],
    ("llmanim.base.shapes", "TokenBox"): ["highlight", "shake"],
    ("llmanim.tokenization.token_box", "TokenBox"): ["highlight", "shake", "pop_in", "pop_out"],
    ("llmanim.base.shapes", "LabeledBlock"): ["highlight", "expand_to"],
    ("llmanim.base.shapes", "SoftmaxCurve"): ["set_temperature", "show_values"],
    ("llmanim.base.shapes", "MathLabel"): ["write", "unwrite"],
    ("llmanim.base.shapes", "ConnectionLine"): ["draw", "activate", "pulse_all"],
    ("llmanim.tokenization.token_box", "TokenRow"): ["boxes", "appear"],
}


@pytest.mark.parametrize("module, name",
                         [(m, n) for m, ns in DOCUMENTED.items() for n in ns])
def test_documented_name_exists(module, name):
    assert hasattr(importlib.import_module(module), name), f"{module}.{name}"


@pytest.mark.parametrize("key, method",
                         [(k, m) for k, ms in METHODS.items() for m in ms])
def test_documented_method_exists(key, method):
    module, cls = key
    assert hasattr(getattr(importlib.import_module(module), cls), method)


def test_readme_quickstart_imports():
    """The exact imports from the README Quick Start must work."""
    from llmanim.base.animations import data_flow_arrow, highlight_sequence  # noqa: F401
    from llmanim.base.shapes import MatrixBox, TokenBox, VectorBar  # noqa: F401
    from llmanim.base.utils import apply_dark_theme, make_attention_weights  # noqa: F401
    from llmanim.styles.colors import HIGHLIGHT_COLOR, TOKEN_COLOR  # noqa: F401
    from llmanim.tokenization.token_box import TokenRow  # noqa: F401
