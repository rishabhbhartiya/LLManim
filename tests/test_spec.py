"""Spec language: validation, schema, loading, subtitles, numerics, HF adapter."""
import json

import numpy as np
import pytest

import llmanim.spec as sp
from llmanim.spec import registry as R


# ───────────────────────── validation ─────────────────────────
@pytest.mark.parametrize("name", sorted(R.BLOCKS))
def test_every_block_example_validates(name):
    errs = sp.validate_spec({"scenes": [R.BLOCKS[name].example]})
    assert errs == [], errs


@pytest.mark.parametrize("template", ["attention.yaml", "stats.yaml", "llm_tour.yaml"])
def test_bundled_starter_specs_validate(template):
    from llmanim.cli import _specs_dir

    spec = sp.load_spec(_specs_dir() / template)
    assert sp.validate_spec(spec) == []


def test_unknown_type_suggests_close_match():
    errs = sp.validate_spec({"scenes": [{"type": "atention", "tokens": ["a"]}]})
    assert len(errs) == 1 and "attention" in errs[0]


def test_all_problems_reported_at_once():
    errs = sp.validate_spec({"format": "wide", "scenes": [
        {"type": "tokens", "tokens": ["a"], "colour": "red"},
        {"type": "hypothesis_test"},
        {"type": "attention", "tokens": ["a", "b", "c"], "weights": [[1, 0], [0, 1]]},
    ]})
    text = "\n".join(errs)
    assert "format" in text and "colour" in text and "statistic" in text and "need 3x3" in text


@pytest.mark.parametrize("scene, needle", [
    ({"type": "attention", "tokens": ["a", "b"], "weights": [[1, 0], [0.5, 0.5]], "query": 9}, "out of range"),
    ({"type": "bar_chart", "labels": ["a", "b"], "values": [1]}, "per frame"),
    ({"type": "bar_chart", "labels": ["a"], "values": [1], "value_format": "{:.1q}"}, "format"),
    ({"type": "distribution", "kind": "normal", "params": {"sigma": -1}}, "must be > 0"),
    ({"type": "distribution", "kind": "normal", "params": {"nope": 1}}, "no parameter"),
    ({"type": "histogram", "data": [1, 2, 3, 4, 5], "generate": {"kind": "normal"}}, "exactly one"),
    ({"type": "regression", "x": [1, 2, 3], "y": [1, 2]}, "same length"),
    ({"type": "sampling", "tokens": ["a", "b"], "logits": [1]}, "logits"),
    ({"type": "bayes_update", "observations": [0, 1, 2]}, "only contain 0 and 1"),
    ({"type": "equation"}, "latex"),
    ({"type": "tokens", "tokens": ["a", "b"], "highlight": [5]}, "out of range"),
    ({"type": "text", "text": "hi", "size": 500}, "<="),
])
def test_specific_validation_messages(scene, needle):
    errs = sp.validate_spec({"scenes": [scene]})
    assert errs and any(needle in e for e in errs), errs


def test_empty_and_malformed_specs():
    assert sp.validate_spec({"scenes": []})
    assert sp.validate_spec({"title": 3, "scenes": [{"type": "title", "text": "x"}]})
    assert sp.validate_spec("nope")


# ───────────────────────── loading ─────────────────────────
def test_load_json_text_yaml_text_and_files(tmp_path):
    d = {"scenes": [{"type": "title", "text": "x"}]}
    assert sp.load_spec(json.dumps(d)) == d
    assert sp.load_spec("scenes:\n  - type: title\n    text: x\n") == d
    (tmp_path / "a.json").write_text(json.dumps(d))
    (tmp_path / "a.yaml").write_text("scenes:\n  - {type: title, text: x}\n")
    assert sp.load_spec(tmp_path / "a.json") == d
    assert sp.load_spec(str(tmp_path / "a.yaml")) == d
    assert sp.load_spec(d) is d


def test_load_errors():
    with pytest.raises(sp.SpecError, match="not found"):
        sp.load_spec("missing.yaml")
    with pytest.raises(sp.SpecError):
        sp.load_spec("{ not json")


# ───────────────────────── schema ─────────────────────────
@pytest.fixture(scope="module")
def schema():
    return sp.json_schema()


def test_schema_is_valid_json_schema(schema):
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(schema)
    json.dumps(schema)


@pytest.mark.parametrize("name", sorted(R.BLOCKS))
def test_schema_accepts_every_block_example(schema, name):
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate({"scenes": [R.BLOCKS[name].example]}, schema)


def test_schema_rejects_what_the_validator_rejects(schema):
    jsonschema = pytest.importorskip("jsonschema")
    v = jsonschema.Draft202012Validator(schema)
    bad = [{"type": "tokens"}, {"type": "tokens", "tokens": ["a"], "colour": 1},
           {"type": "nonsense"}, {"type": "text", "text": "x", "size": 500},
           {"type": "distribution", "kind": "weibull"}]
    for scene in bad:
        assert not v.is_valid({"scenes": [scene]}), scene
        assert sp.validate_spec({"scenes": [scene]}), scene


def test_markdown_reference_lists_every_block():
    md = sp.markdown_reference()
    for name in R.BLOCKS:
        assert f"### `{name}`" in md


# ───────────────────────── numerics / adapters ─────────────────────────
def test_srt_formatting(tmp_path):
    from llmanim.spec.runtime import _srt_time, write_srt

    assert _srt_time(3661.5) == "01:01:01,500"
    p = tmp_path / "a.srt"
    write_srt([(0, 2.5, "Hello"), (3, 4, "World")], p)
    text = p.read_text()
    assert "1\n00:00:00,000 --> 00:00:02,500\nHello" in text and "\n2\n" in text


def test_distribution_registry():
    from llmanim.stats import best_step, frozen, support
    from llmanim.stats.dist import check_params, is_discrete

    assert check_params("normal", {"sigma": 2, "mu": 1}) == []
    assert check_params("uniform", {"a": 3, "b": 1})
    lo, hi = support(frozen("normal"), "normal")
    assert lo < -3 and hi > 3
    assert is_discrete("poisson") and not is_discrete("beta")
    assert best_step(8.4, 9) == 1.0


def test_hf_adapter_with_fake_tensors():
    from llmanim.hf import attention_from_outputs, clean_token

    class Fake:
        def __init__(self, a):
            self.a = a

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    rng = np.random.default_rng(0)
    att = [Fake(rng.random((1, 4, 3, 3))) for _ in range(2)]
    toks, m = attention_from_outputs(["Ġthe", "Ġcat", "##s"], att)
    assert toks == ["the", "cat", "s"] and m.shape == (3, 3)
    assert np.allclose(m, att[-1].a[0].mean(axis=0))
    assert np.allclose(attention_from_outputs(["a", "b", "c"], att, 0, 2)[1], att[0].a[0][2])
    for kw in ({"layer": 5}, {"head": 9}, {"head": "max"}):
        with pytest.raises(ValueError):
            attention_from_outputs(["a", "b", "c"], att, **kw)
    with pytest.raises(ValueError):
        attention_from_outputs(["a", "b"], att)  # token count mismatch
    assert clean_token("▁hello") == "hello"


def test_attention_model_preflight_without_extras(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "transformers", None)
    errs = R.preflight({"scenes": [{"type": "attention", "model": "gpt2", "text": "hi"}]}, ".")
    assert errs and "llmanim[hf]" in errs[0]


def test_histogram_csv_preflight(tmp_path):
    spec = {"scenes": [{"type": "histogram", "csv": "nope.csv"}]}
    assert "not found" in R.preflight(spec, tmp_path)[0]
    (tmp_path / "d.csv").write_text("score\n" + "\n".join(str(i) for i in range(30)))
    assert R.preflight({"scenes": [{"type": "histogram", "csv": "d.csv", "column": "score"}]}, tmp_path) == []
    bad = R.preflight({"scenes": [{"type": "histogram", "csv": "d.csv", "column": "zzz"}]}, tmp_path)
    assert bad and "not found" in bad[0]


# ───────────────────────── real renders (slow) ─────────────────────────
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(set(R.BLOCKS) - {"image"}))      # image needs a file: see test_batch5
def test_every_block_renders(tmp_path, name):
    res = sp.render({"title": name, "scenes": [R.BLOCKS[name].example]}, out=tmp_path, quality="l")
    assert res.video.exists() and res.video.stat().st_size > 2000
    assert res.duration > 1


@pytest.mark.slow
def test_narration_exports_srt_and_pacing(tmp_path):
    spec = {"title": "narr", "scenes": [
        {"type": "text", "text": "Hello", "narration": "One two three four five six seven eight nine ten."},
        {"type": "text", "text": "World", "narration": "Short one."}]}
    res = sp.render(spec, out=tmp_path)
    assert res.srt.exists() and res.transcript.exists()
    assert len(res.cues) == 2
    first = res.cues[0]
    assert first[1] - first[0] >= 10 / 2.6 - 0.1          # scene lasts at least the narration
    assert res.cues[1][0] >= first[1]                      # cues do not overlap
    assert "Short one." in res.srt.read_text()


@pytest.mark.slow
@pytest.mark.parametrize("fmt, size", [("vertical", (480, 854)), ("square", (480, 480)), ("landscape", (854, 480))])
def test_formats_have_the_right_dimensions(tmp_path, fmt, size):
    import subprocess

    res = sp.render({"title": fmt, "scenes": [R.BLOCKS["tokens"].example]}, out=tmp_path, fmt=fmt)
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                                   "stream=width,height", "-of", "csv=p=0", str(res.video)]).decode().strip()
    assert tuple(int(v) for v in out.split(",")) == size


@pytest.mark.slow
def test_only_renders_a_single_scene(tmp_path):
    spec = {"title": "only", "scenes": [R.BLOCKS["text"].example, R.BLOCKS["tokens"].example]}
    full = sp.render(spec, out=tmp_path / "a")
    one = sp.render(spec, out=tmp_path / "b", only=1)
    assert one.duration < full.duration
    with pytest.raises(sp.SpecError):
        sp.render(spec, out=tmp_path / "c", only=9)


@pytest.mark.slow
def test_render_refuses_invalid_spec_before_rendering(tmp_path):
    with pytest.raises(sp.SpecError) as e:
        sp.render({"scenes": [{"type": "tokens"}]}, out=tmp_path)
    assert "tokens" in str(e.value) and not list(tmp_path.glob("*.mp4"))


@pytest.mark.slow
def test_renders_without_latex(tmp_path, latex_off):
    spec = {"title": "nolatex", "scenes": [R.BLOCKS["equation"].example, R.BLOCKS["hypothesis_test"].example]}
    assert sp.render(spec, out=tmp_path).video.exists()


# ───────────────────────── variants: paths the block examples do not take ─────────────────────────
VARIANTS = {
    "bar_race_sorted_frames": {"type": "bar_chart", "labels": ["A", "B", "C"], "frames": ["1", "2", "3"],
                               "values": [[1, 2, 3], [3, 2, 1], [2, 5, 1]], "sort": True, "value_format": "{:.0f}B"},
    "bar_vertical": {"type": "bar_chart", "labels": ["a", "b", "c"], "values": [3, 9, 5], "orientation": "vertical"},
    "binomial_sweep_shade": {"type": "distribution", "kind": "binomial", "params": {"n": 20, "p": 0.5},
                             "sweep": {"param": "p", "values": [0.5, 0.2]}, "shade": {"lo": 8, "hi": 12}},
    "poisson_open_tail": {"type": "distribution", "kind": "poisson", "params": {"mu": 4}, "shade": {"lo": 6}},
    "t_sweep": {"type": "distribution", "kind": "t", "params": {"df": 3},
                "sweep": {"param": "df", "values": [3, 30]}},
    "chi2_beta_gamma": {"type": "distribution", "kind": "gamma", "params": {"k": 2, "theta": 1.5}},
    "t_left_tail": {"type": "hypothesis_test", "statistic": -2.1, "test": "t", "df": 8, "tail": "left"},
    "z_right_tail_ns": {"type": "hypothesis_test", "statistic": 1.1, "tail": "right"},
    "sampling_top_p": {"type": "sampling", "tokens": ["a", "b", "c", "d"], "logits": [3, 2, 1, -1],
                       "temperature": [0.7, 1.5], "top_p": 0.8},
    "attention_wide_auto": {"type": "attention", "tokens": [f"w{i}" for i in range(18)], "weights": "auto"},
    "equation_steps": {"type": "equation", "steps": ["x^2 + 2x + 1", "(x+1)^2"]},
    "line_legend_left": {"type": "line_chart", "x": [1, 2, 3, 4], "series": {"fall": [9, 6, 4, 3], "rise": [1, 2, 6, 12]}},
    "line_legend_right": {"type": "line_chart", "x": [1, 2, 3, 4], "series": {"fall": [12, 6, 4, 3], "flat": [1, 1, 1, 1]}},
    "many_tokens": {"type": "tokens", "tokens": [f"t{i}" for i in range(20)], "highlight": [0, 19]},
    "histogram_inline": {"type": "histogram", "data": list(range(40)), "bins": [4, 12]},
    "regression_inline_no_residuals": {"type": "regression", "x": [1, 2, 3, 4, 5], "y": [2, 4, 5, 4, 6], "residuals": False},
    "bayes_explicit": {"type": "bayes_update", "prior": {"a": 2, "b": 2}, "observations": [1, 1, 0, 1, 1, 1, 0, 1]},
    "clt_binomial_source": {"type": "clt", "source": "binomial", "params": {"n": 1, "p": 0.3}, "n": [1, 5, 30], "samples": 500},
}


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variants_validate(name):
    assert sp.validate_spec({"scenes": [VARIANTS[name]]}) == []


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variants_render(tmp_path, name):
    res = sp.render({"title": name, "scenes": [VARIANTS[name]]}, out=tmp_path, quality="l")
    assert res.video.exists() and res.duration > 1


def test_yaml_boolean_trap_gets_a_helpful_message():
    spec = sp.load_spec("scenes:\n  - type: tokens\n    tokens: [the, cat, on, the, mat]\n")
    msg = " ".join(sp.validate_spec(spec))
    assert "YAML read it as true/false" in msg and "quotes" in msg
    spec = sp.load_spec("scenes:\n  - type: tokens\n    tokens: [year, 2024]\n")
    assert 'put quotes around it ("2024")' in " ".join(sp.validate_spec(spec))
    ok = sp.load_spec('scenes:\n  - type: tokens\n    tokens: [the, "on", "2024"]\n')
    assert sp.validate_spec(ok) == []
