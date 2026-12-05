"""Interpretability, code, training, efficiency, alignment, BPE and image scenes."""
import numpy as np
import pytest

import llmanim.spec as sp
from llmanim.spec import registry as R


# ───────────────────────── pure functions ─────────────────────────
def test_bpe_reproduces_the_classic_textbook_example():
    """Sennrich et al.'s toy corpus: low, lower, newest, widest."""
    from llmanim.spec.blocks_more import bpe_merges

    _, steps = bpe_merges({"low": 5, "lower": 2, "newest": 6, "widest": 3}, 5)
    assert [(a + b, n) for (a, b), n, *_ in steps] == [("es", 9), ("est", 9), ("lo", 7), ("low", 7), ("ne", 6)]
    assert steps[-1][3]["newest"] == ["ne", "w", "est"]
    assert steps[-1][3]["lower"] == ["low", "e", "r"]


def test_bpe_is_deterministic_and_stops_when_nothing_is_left():
    from llmanim.spec.blocks_more import bpe_merges

    a = bpe_merges({"ab": 3, "cd": 3}, 4)[1]
    assert a == bpe_merges({"ab": 3, "cd": 3}, 4)[1]
    assert len(a) == 2                                   # only two merges exist
    assert sp.validate_spec({"scenes": [{"type": "bpe_train", "words": {"ab": 1, "cd": 1}, "merges": 5}]})


def test_optimizer_paths_show_the_textbook_behaviour():
    from llmanim.spec.blocks_more import optimizer_path

    f = lambda P: 0.5 * (P[-1][0] ** 2 + 30 * P[-1][1] ** 2)       # noqa: E731
    sgd, mom, adam = (optimizer_path(k, 30, 40) for k in ("sgd", "momentum", "adam"))
    assert f(mom) < f(adam) < f(sgd)                                # momentum fastest, SGD slowest
    assert (np.diff(np.sign(sgd[:, 1])) != 0).sum() >= 30           # SGD zig-zags across the valley
    assert (np.diff(np.sign(adam[:, 1])) != 0).sum() <= 6           # Adam heads straight for it
    assert f(sgd) < f(np.array([[-3.2, 0.8]]))                      # and everything still descends


def test_lr_schedules():
    from llmanim.spec.blocks_more import lr_at

    t = np.array([0, 500, 1000, 10000])
    for kind in ("warmup_cosine", "warmup_linear"):
        v = lr_at(kind, t, 3e-4, 10000, 1000, 0.1)
        assert v[0] == 0 and v[1] == pytest.approx(1.5e-4) and v[2] == pytest.approx(3e-4)
        assert v[3] == pytest.approx(3e-5)                           # decays to min_lr_ratio * peak
    assert lr_at("constant", np.array([5000]), 1e-3, 10000, 100, 0.1)[0] == pytest.approx(1e-3)
    steps = lr_at("step", np.array([2000, 5000, 9000]), 1.0, 10000, 0, 0.1)
    assert list(steps) == [1.0, 0.3, 0.1]


def test_logit_lens_numerics_match_a_manual_softmax():
    from llmanim.hf import logit_lens_from_hidden

    rng = np.random.default_rng(0)
    W, hidden = rng.normal(size=(50, 8)), [rng.normal(size=(1, 5, 8)) for _ in range(4)]
    probs = logit_lens_from_hidden(hidden, W, [3, 7, 11])
    assert probs.shape == (4, 3)
    v = hidden[2][0, -1]
    logits = W @ v
    expected = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    assert np.allclose(probs[2], expected[[3, 7, 11]])
    # a final norm is applied to the vector before decoding
    normed = logit_lens_from_hidden(hidden, W, [3], final_norm=lambda x: x * 0)
    assert np.allclose(normed, normed[0])                            # zero vector: every layer identical


def test_logit_lens_summary_and_synthetic_curve():
    from llmanim.spec.blocks_interp import lens_summary, synthetic_lens

    probs = synthetic_lens(12, 5, answer=0, seed=3)
    assert np.allclose(probs.sum(axis=1), 1)
    first = lens_summary(probs, 0)
    assert first is not None and probs[first:].argmax(axis=1).tolist() == [0] * (12 - first)
    assert probs[0].argmax() != 0                                    # the answer is NOT top-1 in layer 0
    assert lens_summary(np.array([[0.1, 0.9], [0.8, 0.2]]), 0) == 1      # answer becomes top-1 at layer 1 and stays
    assert lens_summary(np.array([[0.9, 0.1], [0.2, 0.8]]), 0) is None


def test_induction_detection():
    from llmanim.spec.blocks_interp import find_induction

    assert find_induction(["Harry", "Potter", "was", "Harry"]) == 0
    assert find_induction(["a", "b", "c", "d"]) is None
    assert find_induction(["x", "y", "x"]) == 0                      # [A][B] directly followed by [A] is valid
    assert find_induction(["x", "x"]) is None                        # B would be the query itself
    assert find_induction(["A", "B", "z", "A", "C", "A"]) == 3       # the latest earlier copy wins


def test_attention_pattern_matrices_are_valid_attention():
    from llmanim.spec.blocks_interp import PATTERNS, pattern_matrix

    toks = ["The", "cat", "sat", ".", "The", "cat", "sat", "."]
    for kind in PATTERNS:
        W = pattern_matrix(kind, toks)
        assert np.allclose(W.sum(axis=1), 1) and (W >= 0).all()
        assert np.allclose(np.triu(W, 1), 0), f"{kind} attends to the future"
    ind = pattern_matrix("induction", toks)
    assert [int(ind[q].argmax()) for q in (4, 5, 6, 7)] == [1, 2, 3, 4]    # the off-diagonal stripe


def test_code_tokenizer_colours_and_columns():
    from llmanim.spec.blocks_code import THEME, tokenize_lines

    lines = tokenize_lines("def f(x):\n    return x @ 2  # hi", "python")
    assert lines[0][0] == (0, "def", THEME["keyword"])
    assert (4, "return", THEME["keyword"]) in lines[1]
    assert any(c == THEME["number"] for _, t, c in lines[1] if t == "2")
    assert any(c == THEME["comment"] for _, t, c in lines[1] if t == "hi")
    assert tokenize_lines("a\n\nb", "python")[1] == []                # blank lines keep their place


def test_chapters_format():
    from llmanim.spec.runtime import _stamp, write_chapters

    assert _stamp(5) == "00:05" and _stamp(65) == "01:05" and _stamp(3725) == "1:02:05"


# ───────────────────────── validation ─────────────────────────
@pytest.mark.parametrize("scene, needle", [
    ({"type": "logit_lens", "candidates": ["a", "b"], "answer": "z"}, "must be one of the candidates"),
    ({"type": "logit_lens", "candidates": ["a", "b"], "probs": [[0.5, 0.5, 0.1], [0.4, 0.6, 0.2]]}, "3 columns"),
    ({"type": "logit_lens", "candidates": ["a", "b"], "probs": [[2, -1], [0.4, 0.6]]}, "between 0 and 1"),
    ({"type": "induction_heads", "tokens": ["a", "b", "c", "d"]}, "must also appear earlier"),
    ({"type": "attention_patterns", "patterns": ["previous_token", "zigzag"]}, "unknown pattern"),
    ({"type": "code", "code": "x = 1", "language": "klingon"}, "unknown language"),
    ({"type": "code", "code": "a\nb", "highlight": [[1, 9]]}, "lines must satisfy"),
    ({"type": "code", "code": "\n".join("x" for _ in range(40))}, "maximum is 28"),
    ({"type": "lr_schedule", "warmup_steps": 5000, "steps": 1000}, "must be smaller"),
    ({"type": "lr_schedule", "schedules": ["linear_up"]}, "needs 1-4"),
    ({"type": "optimizer_race", "optimizers": ["rmsprop"]}, "needs 1-3"),
    ({"type": "speculative_decoding", "draft": ["a", "b"], "accepted": 5}, "cannot exceed"),
    ({"type": "bpe_train", "words": {"a": 1}}, "between 2 and 6"),
    ({"type": "preference_pairs", "method": "ppo"}, "one of"),
])
def test_new_scene_validation_messages(scene, needle):
    errs = sp.validate_spec({"scenes": [scene]})
    assert errs and any(needle in e for e in errs), errs


def test_yaml_colon_trap_hint():
    with pytest.raises(sp.SpecError) as e:
        sp.load_spec("scenes:\n  - type: text\n    text: x\n    narration: Three jobs: one, two\n")
    assert "must be quoted" in e.value.errors[0]


def test_starter_templates_all_validate():
    from llmanim import cli

    for name, fname in cli.TEMPLATES.items():
        assert sp.validate_spec(sp.load_spec(cli._specs_dir() / fname)) == [], name


def test_image_preflight(tmp_path):
    assert "not found" in R.preflight({"scenes": [{"type": "image", "path": "nope.png"}]}, tmp_path)[0]
    (tmp_path / "bad.png").write_text("not an image")
    assert "cannot read" in R.preflight({"scenes": [{"type": "image", "path": "bad.png"}]}, tmp_path)[0]
    from PIL import Image
    Image.new("RGB", (40, 20), "red").save(tmp_path / "ok.png")
    assert R.preflight({"scenes": [{"type": "image", "path": "ok.png"}]}, tmp_path) == []


def test_logit_lens_model_preflight_without_extras(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "transformers", None)
    errs = R.preflight({"scenes": [{"type": "logit_lens", "model": "gpt2"}]}, ".")
    assert errs and "llmanim[hf]" in errs[0]


# ───────────────────────── real renders ─────────────────────────
VARIANTS = {
    "code_js_no_numbers": {"type": "code", "language": "javascript", "line_numbers": False,
                           "code": "const f = (x) => x * 2;\nconsole.log(f(21));", "highlight": [1]},
    "code_shorthand_highlights": {"type": "code", "code": "a = 1\nb = 2\nc = a + b\nprint(c)", "highlight": [1, [2, 3], {"lines": 4, "note": "done"}]},
    "code_no_highlight_blank_lines": {"type": "code", "code": "import os\n\n\ndef main():\n    pass"},
    "lens_custom": {"type": "logit_lens", "candidates": ["x", "y", "z"], "probs": [[0.2, 0.5, 0.3], [0.3, 0.4, 0.3], [0.7, 0.2, 0.1]]},
    "lens_many_layers": {"type": "logit_lens", "layers": 32},
    "induction_long": {"type": "induction_heads", "tokens": ["A", "B", "c", "d", "e", "f", "g", "A", "x", "y", "A"]},
    "patterns_six": {"type": "attention_patterns", "patterns": ["previous_token", "self", "first_token", "uniform", "local_window", "induction"]},
    "lr_all": {"type": "lr_schedule", "schedules": ["warmup_cosine", "warmup_linear", "constant", "step"]},
    "lr_no_warmup": {"type": "lr_schedule", "warmup_steps": 0},
    "optimizer_single": {"type": "optimizer_race", "optimizers": ["adam"], "ravine": 10},
    "spec_all_accepted": {"type": "speculative_decoding", "draft": ["a", "b", "c"], "accepted": 3, "correction": "d"},
    "spec_none_accepted": {"type": "speculative_decoding", "draft": ["a", "b"], "accepted": 0, "correction": "z"},
    "flash_big_grid": {"type": "flash_attention", "tiles": 6, "context": 128},
    "pref_dpo": {"type": "preference_pairs", "method": "dpo"},
    "bpe_more_merges": {"type": "bpe_train", "words": {"hug": 10, "pug": 5, "pun": 12, "bun": 4}, "merges": 7},
}


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variants_validate(name):
    assert sp.validate_spec({"scenes": [VARIANTS[name]]}) == []


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variants_render(tmp_path, name):
    res = sp.render({"title": name, "scenes": [VARIANTS[name]]}, out=tmp_path)
    assert res.video.exists() and res.duration > 1


@pytest.mark.slow
def test_image_scene_renders(tmp_path):
    import json
    from PIL import Image

    Image.new("RGB", (320, 180), (200, 60, 60)).save(tmp_path / "logo.png")
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"title": "img", "scenes": [{"type": "image", "path": "logo.png", "caption": "a logo"}]}))
    assert sp.render(spec, out=tmp_path / "out").video.exists()


@pytest.mark.slow
def test_chapters_file_is_written(tmp_path):
    spec = {"title": "ch", "scenes": [{"type": "title", "text": "Intro"}, {"type": "text", "heading": "One", "text": "a"},
                                      {"type": "text", "heading": "Two", "text": "b"}]}
    res = sp.render(spec, out=tmp_path)
    lines = res.chapters.read_text().strip().splitlines()
    assert lines[0] == "00:00 Intro" and lines[1].endswith(" One") and lines[2].endswith(" Two")
