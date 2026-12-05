"""Component-backed and new LLM scenes, plus regression tests for bugs fixed in the old components."""
import numpy as np
import pytest

import llmanim.spec as sp
from llmanim.spec import registry as R

ASSET_VARIANTS = {
    "ffn_relu_small": {"type": "ffn", "d_model": 64, "d_ff": 256, "activation": "relu"},
    "ffn_silu": {"type": "ffn", "activation": "silu"},
    "moe_top1": {"type": "moe_router", "n_experts": 4, "top_k": 1},
    "block_llama": {"type": "transformer_block", "style": "llama"},
    "stack_encoder": {"type": "layer_stack", "n_layers": 3, "style": "encoder"},
    "layer_norm_compact": {"type": "layer_norm", "compact": True},
    "rms_norm_compact": {"type": "rms_norm", "compact": True},
    "overview_bert": {"type": "model_overview", "style": "bert", "n_layers": 6},
    "space_custom": {"type": "embedding_space", "points": {"cat": [1, 1], "dog": [1.4, 0.8], "car": [-2, -1]},
                     "analogies": [["cat", "dog"]]},
    "rope_pair3": {"type": "rope", "d_model": 128, "dim_pair": 3},
    "context_overflow": {"type": "context_window", "overflow": True},
    "kv_custom": {"type": "kv_cache", "tokens": ["a", "b", "c"], "max_seq_len": 6},
    "loop_short": {"type": "inference_loop", "prompt": ["Hi"], "generated": ["there"], "show_kv_cache": False},
    "bpe_double": {"type": "bpe_merge", "tokens": ["l", "o", "l", "o"], "pair": ["l", "o"]},
    "pipeline_loop": {"type": "pipeline", "steps": ["Plan", "Act", "Observe"], "loop": True, "loop_label": "repeat"},
    "pipeline_two": {"type": "pipeline", "steps": ["Train", "Deploy"]},
    "lora_rank1": {"type": "lora", "d_in": 1024, "d_out": 2048, "rank": 1},
    "quant_2bit": {"type": "quantization", "bits": [2]},
    "scaling_points": {"type": "scaling_law", "points": [[1e3, 5], [1e4, 3.1], [1e5, 2.0], [1e6, 1.3]]},
    "gd_bumpy": {"type": "gradient_descent", "function": "bumpy", "learning_rates": [0.05, 0.2], "steps": 8},
}


@pytest.mark.parametrize("name", sorted(ASSET_VARIANTS))
def test_asset_variants_validate(name):
    assert sp.validate_spec({"scenes": [ASSET_VARIANTS[name]]}) == []


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(ASSET_VARIANTS))
def test_asset_variants_render(tmp_path, name):
    res = sp.render({"title": name, "scenes": [ASSET_VARIANTS[name]]}, out=tmp_path, quality="l")
    assert res.video.exists() and res.duration > 1


@pytest.mark.parametrize("scene, needle", [
    ({"type": "moe_router", "n_experts": 4, "top_k": 6}, "cannot exceed"),
    ({"type": "activation_functions", "functions": ["relu", "swoosh"]}, "swoosh"),
    ({"type": "layer_norm", "values": [1, 2]}, "3 and 10"),
    ({"type": "embedding_lookup", "token_id": 50, "vocab_size": 32}, "smaller than"),
    ({"type": "embedding_space", "analogies": [["king", "banana"]]}, "not in the space"),
    ({"type": "bpe_merge", "tokens": ["a", "b"], "pair": ["x", "y"]}, "never appears"),
    ({"type": "kv_cache", "tokens": ["a", "b", "c", "d"], "max_seq_len": 3}, "smaller than"),
    ({"type": "context_window", "max_tokens": 8, "fill": 12}, "cannot exceed"),
    ({"type": "pipeline", "steps": ["only"]}, "between 2 and 7"),
    ({"type": "pipeline", "steps": ["a", "b"], "details": ["x"]}, "'details' has 1"),
    ({"type": "lora", "d_in": 64, "d_out": 64, "rank": 64}, "smaller than"),
    ({"type": "quantization", "bits": [1, 9]}, "between 2 and 8"),
    ({"type": "scaling_law", "points": [[1, 2], [2, -1], [3, 1]]}, "positive"),
    ({"type": "gradient_descent", "learning_rates": []}, "between 1 and 4"),
    ({"type": "transformer_block", "style": "mamba"}, "one of"),
])
def test_asset_validation_messages(scene, needle):
    errs = sp.validate_spec({"scenes": [scene]})
    assert errs and any(needle in e for e in errs), errs


# ───────── regression tests for bugs found in the pre-existing components ─────────
def _quiet():
    from manim import config

    config.verbosity = "CRITICAL"


@pytest.mark.parametrize("module, cls", [
    ("llmanim.feedforward.ffn", "FFNBlock"),                        # hex string passed to interpolate_color
    ("llmanim.feedforward.ffn", "DimensionExpansionAnim"),          # same
    ("llmanim.output.logits_sampling", "KVCacheAnim"),              # COMPONENT_COLORS["key"] did not exist
    ("llmanim.embeddings.embedding_lookup", "TokenToVectorAnim"),   # Rectangle(corner_radius=...)
])
def test_formerly_crashing_components_construct(module, cls):
    from importlib import import_module

    _quiet()
    assert getattr(import_module(module), cls)().width > 0


def test_fonts_resolve_to_something_installed_or_default():
    from llmanim.styles import fonts

    for role in ("DISPLAY", "SANS", "MONO", "MONO_ALT", "SERIF"):
        name = getattr(fonts.FONTS, role)
        assert name == "" or not fonts._AVAILABLE or name in fonts._AVAILABLE, (role, name)


def test_norm_blocks_are_self_contained():
    """Formulas used to be pinned to the *frame* top (to_edge), inflating the block's bounding box."""
    from llmanim.normalization.layer_norm import LayerNormBlock, RMSNormBlock

    _quiet()
    v = [0.5, -1.2, 2.0, 0.1, -0.4, 1.3]
    assert RMSNormBlock(values=v).height < 5.0
    assert LayerNormBlock(values=v).height < 5.5


def test_norm_stages_are_playable_in_groups():
    from manim import Animation, Scene, tempconfig

    from llmanim.normalization.layer_norm import LayerNormBlock, RMSNormBlock

    _quiet()
    for cls in (LayerNormBlock, RMSNormBlock):
        stages = cls(values=[0.5, -1.2, 2.0, 0.1, -0.4, 1.3]).animate_stages()
        assert len(stages) >= 4
        assert all(isinstance(a, Animation) for st in stages for a in st)

    played = []

    class T(Scene):
        def construct(self):
            m = LayerNormBlock(values=[0.5, -1.2, 2.0, 0.1, -0.4, 1.3])
            for st in m.animate_stages():
                self.play(*st, run_time=0.05)
                played.append(len(st))

    with tempconfig({"dry_run": True, "write_to_movie": False, "disable_caching": True,
                     "verbosity": "CRITICAL", "progress_bar": "none"}):
        T().render()
    assert len(played) == len(LayerNormBlock(values=[1, 2, 3]).animate_stages())


def test_model_table_shows_full_model_names():
    from llmanim.full_model import ModelComparisonTable

    _quiet()
    t = ModelComparisonTable()
    first_col = [row[0] for row in t._all_cells]
    other_col = [row[1] for row in t._all_cells]
    assert first_col[0].width > other_col[0].width * 1.5   # names get a wider column


def test_architecture_selector_separators_match_columns():
    from manim import DashedLine

    from llmanim.full_model import ArchitectureSelector

    _quiet()
    a = ArchitectureSelector()
    seps = [m for m in a.submobjects if isinstance(m, DashedLine)]
    assert seps and all(s.height < 8 for s in seps)
    assert a.height < 8


def test_inference_counter_is_anchored_below_the_forward_box():
    from llmanim.full_model import InferenceLoopAnim

    _quiet()
    m = InferenceLoopAnim(prompt_tokens=["a"], generated_tokens=["b", "c"], max_seq_len=4)
    m.generate_step(0)
    below = m._counter.get_center()[1] < m._fwd_box.get_center()[1]
    assert below and abs(m._counter.get_center()[0] - m._fwd_box.get_center()[0]) < 3


def test_bpe_step_display_plays_with_current_manim():
    from manim import Scene, tempconfig

    from llmanim.tokenization.token_box import BPEStepDisplay

    _quiet()

    class T(Scene):
        def construct(self):
            BPEStepDisplay(before_tokens=["l", "o", "w"], pair_to_merge=("l", "o"),
                           after_tokens=["lo", "w"], step_number=1, pair_freq=3).play_full(self)

    with tempconfig({"dry_run": True, "write_to_movie": False, "disable_caching": True,
                     "verbosity": "CRITICAL", "progress_bar": "none"}):
        T().render()


def test_fit_can_grow_small_components():
    from manim import Square

    from llmanim.spec.runtime import SpecScene

    sc = SpecScene({"scenes": []})
    tiny = Square(0.5)
    sc.fit(tiny)                       # default: never enlarges
    assert tiny.width == pytest.approx(0.5)
    sc.fit(tiny, grow=3.0)
    assert 0.5 < tiny.width <= 1.5 + 1e-6
