"""
Component sweep: every public component must construct, and every parameterless animation method it
offers must actually play. This is what found the crashes in FFNBlock, KVCacheAnim, PositionBadges,
TokenSelectionAnim ... - components nothing else in the repo ever rendered.

A newly added component with required arguments must be added to EXPLICIT (or fit the name-based
guesses below), otherwise ``test_every_component_is_covered`` fails.
"""
import importlib
import inspect

import numpy as np
import pytest
from manim import Animation, Dot, Mobject, Scene, Square, tempconfig

MODULES = [
    "llmanim.base.shapes", "llmanim.base.animations", "llmanim.tokenization.token_box",
    "llmanim.attention.qkv_projection", "llmanim.attention.attention_score", "llmanim.attention.multi_head",
    "llmanim.attention.attention_output", "llmanim.blocks.transformer_block",
    "llmanim.embeddings.embedding_lookup", "llmanim.embeddings.positional_encoding",
    "llmanim.feedforward.ffn", "llmanim.normalization.layer_norm", "llmanim.output.logits_sampling",
    "llmanim.full_model",
]
V = [0.5, -1.2, 2.0, 0.1, -0.4, 1.3]
LG = [4.0, 2.6, 2.3, 0.4, -1.0]
TK = ["Paris", "London", "Rome", "pizza", "cat"]


def _bar():
    from llmanim.output.logits_sampling import LogitsBar

    return LogitsBar(logits=LG, tokens=TK)


# Components whose constructors need other objects or specially shaped data.
EXPLICIT = {
    "ConnectionLine": lambda m: m.ConnectionLine([Dot().shift([-2, i * .5, 0]) for i in range(3)],
                                                 [Dot().shift([2, i * .5, 0]) for i in range(3)]),
    "DimensionBrace": lambda m: m.DimensionBrace(Square(2)),
    "DotProductAnim": lambda m: m.DotProductAnim(q_vec=V[:4], k_vec=V[2:]),
    "AttentionOutputVector": lambda m: m.AttentionOutputVector(output_values=V, weights=[0.6, 0.3, 0.1]),
    "WeightedSumAnim": lambda m: m.WeightedSumAnim(value_rows=[V[:4], V[1:5], V[2:6]], weights=[0.6, 0.3, 0.1]),
    "SubLayerBox": lambda m: m.SubLayerBox("attention"),
    "ResidualStream": lambda m: m.ResidualStream(sublayer=m.SubLayerBox("attention")),
    "GammaBetaAnim": lambda m: m.GammaBetaAnim(normed_values=V),
    "VarianceScaleAnim": lambda m: m.VarianceScaleAnim(centered_values=V),
    "TopKFilter": lambda m: m.TopKFilter(_bar()),
    "TopPFilter": lambda m: m.TopPFilter(_bar()),
    "TokenSelectionAnim": lambda m: m.TokenSelectionAnim(_bar(), ["Paris"]),
    "EmbeddingAddition": lambda m: m.EmbeddingAddition(vec_a=V, vec_b=V[::-1]),
    "SoftmaxAnim": lambda m: m.SoftmaxAnim(scores=[2.0, 1.0, 0.1, -1.0]),
    "LayerNormBlock": lambda m: m.LayerNormBlock(values=V),
    "RMSNormBlock": lambda m: m.RMSNormBlock(values=V),
}


def _guess(name):
    rng = np.random.default_rng(0)
    n = name.lower()
    if n in ("tokens", "labels", "token_labels", "words"):
        return ["the", "cat", "sat", "down"]
    if n in ("scores", "weights", "matrix", "attention_weights", "raw_scores", "masked", "mask", "attn", "data"):
        return rng.random((4, 4))
    if n == "logits":
        return LG
    if n in ("values", "vec", "vector", "embedding", "q", "k", "v", "x"):
        return V
    if n in ("n", "size", "dim", "d_k", "d_model", "seq_len", "n_heads", "num_heads", "rows", "cols", "index"):
        return 4
    return None


def _classes():
    out = []
    for m in MODULES:
        mod = importlib.import_module(m)
        for n, c in inspect.getmembers(mod, inspect.isclass):
            if c.__module__ == m and issubclass(c, Mobject) and not n.startswith("_"):
                out.append((m, n, c, mod))
    return out


def _build(mod, name, cls):
    if name in EXPLICIT:
        return EXPLICIT[name](mod)
    try:
        return cls()
    except TypeError:
        pass
    kw = {}
    for p in inspect.signature(cls.__init__).parameters.values():
        if p.name in ("self", "kwargs", "args") or p.default is not p.empty or \
                p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
            continue
        g = _guess(p.name)
        if g is None:
            raise LookupError(f"{name}: no test arguments for required parameter {p.name!r}; add it to EXPLICIT")
        kw[p.name] = g
    return cls(**kw)


def _anims(r):
    if isinstance(r, Animation):
        return [r]
    if isinstance(r, (list, tuple)):
        return [a for a in r if isinstance(a, Animation)]
    return []


CASES = [(m, n, c, mod) for m, n, c, mod in _classes()]


@pytest.mark.slow
@pytest.mark.parametrize("module, name, cls, mod", CASES, ids=[f"{m.split('llmanim.')[1]}.{n}" for m, n, _, _ in CASES])
def test_component_constructs_and_its_animations_play(module, name, cls, mod):
    from manim import config

    config.verbosity = "CRITICAL"
    obj = _build(mod, name, cls)
    methods = [k for k, v in cls.__dict__.items() if callable(v) and not k.startswith("_")]
    failures = []

    class T(Scene):
        def construct(self):
            self.add(obj)
            for k in methods:
                try:
                    r = getattr(obj, k)()
                except TypeError:
                    continue                              # needs arguments: not testable generically
                except Exception as e:                    # noqa: BLE001
                    failures.append(f"{k}() raised {type(e).__name__}: {e}")
                    continue
                for a in _anims(r):
                    if not getattr(a, "animations", True):
                        continue                          # e.g. zoom_out() before zoom_into(): legitimately empty
                    try:
                        self.play(a, run_time=0.02)
                    except Exception as e:                # noqa: BLE001
                        failures.append(f"{k}: playing {type(a).__name__} raised {type(e).__name__}: {e}")
                        break

    with tempconfig({"dry_run": True, "write_to_movie": False, "disable_caching": True,
                     "verbosity": "CRITICAL", "progress_bar": "none"}):
        T().render()
    assert not failures, failures


def test_every_component_is_covered():
    """No component may be silently untestable: it builds by default, by guessed args, or via EXPLICIT."""
    problems = []
    for m, n, c, mod in CASES:
        try:
            _build(mod, n, c)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{m}.{n}: {type(e).__name__}: {e}")
    assert not problems, problems


def test_no_invalid_run_time_builder_calls():
    """`.animate.foo().run_time(x)` does not exist; it is `.animate(run_time=x).foo()`."""
    import pathlib, re

    root = pathlib.Path(__import__("llmanim").__file__).parent
    bad = [f"{p.name}:{i}" for p in root.rglob("*.py") for i, line in enumerate(p.read_text().splitlines(), 1)
           if re.search(r"\.animate\b[^\n]*\)\.run_time\(", line)]
    assert not bad, bad


def test_no_rectangle_with_corner_radius():
    """`Rectangle` has no corner_radius in current Manim; that needs RoundedRectangle."""
    import ast, pathlib

    root = pathlib.Path(__import__("llmanim").__file__).parent
    bad = []
    for p in root.rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "Rectangle" and \
                    any(k.arg == "corner_radius" for k in n.keywords):
                bad.append(f"{p.name}:{n.lineno}")
    assert not bad, bad


def test_transformer_block_reveals_everything_in_its_bounding_box():
    """The 'Transformer Block (GPT)' brace label used to stay invisible while still counting toward the
    bounding box, so scaling/centring the diagram left the visible part off-centre."""
    from manim import Scene, tempconfig

    from llmanim.blocks.transformer_block import TransformerBlockDiagram

    seen = {}

    class T(Scene):
        def construct(self):
            m = TransformerBlockDiagram(style="gpt")
            self.play(m.appear_animation(), run_time=0.05)
            on_screen = {id(x) for x in self.get_mobject_family_members()}
            seen["brace"] = id(m._brace_group) in on_screen
            seen["io"] = id(m._io_group) in on_screen

    with tempconfig({"dry_run": True, "write_to_movie": False, "disable_caching": True,
                     "verbosity": "CRITICAL", "progress_bar": "none"}):
        T().render()
    assert seen == {"brace": True, "io": True}


def test_sublayer_box_label_stays_readable():
    """`self.fill_color = ...` (a Manim property) used to recolour the label to the box colour."""
    from manim import WHITE

    from llmanim.blocks.transformer_block import SubLayerBox

    for kind in ("attention", "ffn", "ln"):
        try:
            box = SubLayerBox(kind)
        except Exception:
            continue
        assert box._label.get_fill_color().to_hex().upper() == WHITE.to_hex().upper(), kind
        assert box._label.get_fill_color().to_hex() != box._rect.get_fill_color().to_hex(), kind


def test_no_attribute_collides_with_a_manim_property():
    """Assigning self.color / self.fill_color / ... in a Mobject subclass calls Manim's setter, which
    recolours the whole family (children included). Use a different attribute name."""
    import ast
    import pathlib

    banned = {"color", "fill_color", "stroke_color", "fill_opacity", "stroke_opacity", "stroke_width"}
    root = pathlib.Path(__import__("llmanim").__file__).parent
    bad = []
    for p in root.rglob("*.py"):
        if "spec" in p.parts:
            continue
        for n in ast.walk(ast.parse(p.read_text())):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
            for t in targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" and t.attr in banned:
                    bad.append(f"{p.name}:{n.lineno} self.{t.attr}")
    assert not bad, bad


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["appear", "activate", "deactivate"])
def test_sublayer_label_stays_visible_after_the_box_is_animated(tmp_path, stage):
    """Pixel-level: after box.activate() the rectangle used to be drawn over the label, leaving ~18% of it."""
    from pathlib import Path

    from manim import Scene, tempconfig
    from PIL import Image

    from llmanim.blocks.transformer_block import TransformerBlockDiagram

    class T(Scene):
        def construct(self):
            m = TransformerBlockDiagram(style="gpt").scale(1.4)
            self.play(m.appear_animation(), run_time=0.3)
            if stage in ("activate", "deactivate"):
                self.play(m._boxes[1].activate(run_time=0.3), run_time=0.3)
            if stage == "deactivate":
                self.play(m._boxes[1].deactivate(run_time=0.3), run_time=0.3)
            self.wait(0.2)

    with tempconfig({"media_dir": str(tmp_path), "save_last_frame": True, "write_to_movie": False,
                     "quality": "medium_quality", "verbosity": "CRITICAL", "progress_bar": "none",
                     "disable_caching": True}):
        sc = T()
        sc.render()
        img = Path(sc.renderer.file_writer.image_file_path)
    a = np.asarray(Image.open(img).convert("RGB")).astype(int)
    mask = (a[:, :, 0] > 110) & (a[:, :, 0] < 190) & (a[:, :, 1] < 70) & (a[:, :, 2] > 140)    # the purple box
    ys, xs = np.where(mask)
    inner = a[ys.min() + 4:ys.max() - 4, xs.min() + 4:xs.max() - 4].reshape(-1, 3)
    assert (inner.min(axis=1) > 200).mean() > 0.02, f"label not visible after {stage}"
