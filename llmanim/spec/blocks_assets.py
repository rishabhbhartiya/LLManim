"""
Architecture, embedding and inference scenes built from LLManim's component library.

Each scene wraps one of the hand-built components (``llmanim.feedforward``, ``llmanim.blocks``,
``llmanim.normalization`` ...) behind typed, validated spec fields, so a YAML file can use them
without writing Python.
"""

from __future__ import annotations

from importlib import import_module

from manim import FadeIn
from manim import Animation

from llmanim.spec.registry import Param as P
from llmanim.spec.registry import block, cross_check

STYLES = ("gpt", "encoder", "decoder", "llama")


def _cls(path: str):
    mod, name = path.split(":")
    return getattr(import_module(mod), name)


def _activations():
    return tuple(import_module("llmanim.feedforward.ffn")._ACTIVATIONS)


def play(s, res, **kw):
    """Play whatever a component method returned: one Animation, or a list of them."""
    if res is None:
        return
    if isinstance(res, Animation):
        s.play(res, **kw)
    elif isinstance(res, (list, tuple)):
        items = [a for a in res if isinstance(a, Animation)]
        if items:
            s.play(*items, **kw)


# ═════════════════════════════ architecture ═══════════════════════════════════
@block("ffn", "The feed-forward network inside every transformer block: the vector expands from "
       "d_model to d_ff, passes through an activation, then compresses back.",
       [P("d_model", "int", 512, "Model width.", min=2, max=100000),
        P("d_ff", "int", 2048, "Hidden width (often 4x d_model).", min=2, max=400000),
        P("activation", "str", "gelu", "Activation function.", choices=_activations())],
       {"type": "ffn", "heading": "Feed-forward network", "d_model": 512, "d_ff": 2048, "activation": "gelu"},
       "architecture")
def ffn(s, p):
    m = _cls("llmanim.feedforward.ffn:FFNBlock")(d_model=p["d_model"], d_ff=p["d_ff"], activation=p["activation"])
    s.fit(m, grow=2.4)
    play(s, m.build_animation())
    play(s, m.animate_forward_pass())
    play(s, m.highlight_expansion())
    play(s, m.highlight_compression())


@block("activation_functions", "Activation curves (ReLU, GELU, SiLU ...) drawn together, then each highlighted in turn.",
       [P("functions", "list[str]", ["relu", "gelu", "silu"], "Which curves to draw.")],
       {"type": "activation_functions", "heading": "Activation functions", "functions": ["relu", "gelu", "silu"]},
       "architecture")
def activation_functions(s, p):
    m = _cls("llmanim.feedforward.ffn:ActivationCurve")(functions=p["functions"])
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())
    for fn in p["functions"]:
        play(s, m.highlight_curve(fn))
        s.wait(0.4)
    play(s, m.reset_highlight())


@cross_check("activation_functions")
def _act_check(d):
    ok = _activations()
    bad = [f for f in d.get("functions", []) if f not in ok]
    return [f"unknown function(s) {bad}; choose from {list(ok)}"] if bad else []


@block("moe_router", "Mixture-of-Experts routing: a router scores every expert and sends the token "
       "to only the top-k.",
       [P("n_experts", "int", 8, "Number of experts.", min=2, max=16),
        P("top_k", "int", 2, "Experts used per token.", min=1, max=8)],
       {"type": "moe_router", "heading": "Mixture of experts", "n_experts": 8, "top_k": 2}, "architecture")
def moe_router(s, p):
    m = _cls("llmanim.feedforward.ffn:MoERouterAnim")(n_experts=p["n_experts"], top_k=p["top_k"])
    s.fit(m, grow=2.4)
    play(s, m.build_animation())
    play(s, m.highlight_selected())
    play(s, m.dim_unselected())


@cross_check("moe_router")
def _moe_check(d):
    return [f"'top_k' ({d['top_k']}) cannot exceed 'n_experts' ({d['n_experts']})"] \
        if d.get("top_k", 2) > d.get("n_experts", 8) else []


@block("transformer_block", "One transformer block: attention and feed-forward sublayers with "
       "layer norms and residual connections, then data flowing through it.",
       [P("style", "str", "gpt", "Architecture family.", choices=STYLES)],
       {"type": "transformer_block", "heading": "Inside a transformer block", "style": "gpt"}, "architecture")
def transformer_block(s, p):
    m = _cls("llmanim.blocks.transformer_block:TransformerBlockDiagram")(style=p["style"])
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())
    play(s, m.flow_animation())


@block("layer_stack", "N identical blocks stacked: how depth builds up a model.",
       [P("n_layers", "int", 4, "Layers to draw.", min=2, max=24),
        P("style", "str", "gpt", "Architecture family.", choices=STYLES)],
       {"type": "layer_stack", "heading": "Stacking layers", "n_layers": 6}, "architecture")
def layer_stack(s, p):
    m = _cls("llmanim.blocks.transformer_block:LayerStackAnim")(n_layers=p["n_layers"], style=p["style"])
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())
    play(s, m.flow_through_animation())


@block("layer_norm", "LayerNorm step by step: subtract the mean, divide by the spread, then scale and shift.",
       [P("values", "list[num]", [0.5, -1.2, 2.0, 0.1, -0.4, 1.3], "The activation vector (3-10 numbers)."),
        P("compact", "bool", False, "Show a single box instead of every step.")],
       {"type": "layer_norm", "heading": "Layer normalisation", "values": [0.5, -1.2, 2.0, 0.1, -0.4, 1.3]},
       "architecture")
def layer_norm(s, p):
    m = _cls("llmanim.normalization.layer_norm:LayerNormBlock")(values=p["values"], compact=p["compact"])
    s.fit(m, grow=2.4)
    for stage in m.animate_stages():
        play(s, stage)
        s.wait(0.25)


@block("rms_norm", "RMSNorm, the cheaper normalisation used in LLaMA, Mistral and most modern LLMs.",
       [P("values", "list[num]", [0.5, -1.2, 2.0, 0.1, -0.4, 1.3], "The activation vector (3-10 numbers)."),
        P("compact", "bool", False, "Show a single box instead of every step.")],
       {"type": "rms_norm", "heading": "RMSNorm", "values": [0.5, -1.2, 2.0, 0.1, -0.4, 1.3]}, "architecture")
def rms_norm(s, p):
    m = _cls("llmanim.normalization.layer_norm:RMSNormBlock")(values=p["values"], compact=p["compact"])
    s.fit(m, grow=2.4)
    for stage in m.animate_stages():
        play(s, stage)
        s.wait(0.25)


@cross_check("layer_norm")
@cross_check("rms_norm")
def _norm_check(d):
    return ["'values' needs between 3 and 10 numbers"] if not 3 <= len(d.get("values", [])) <= 10 else []


@block("residual_connection", "A residual (skip) connection around a sublayer: x + Sublayer(x).",
       [P("sublayer", "str", "Attention", "Name of the sublayer."),
        P("show_formula", "bool", True, "Show the formula.")],
       {"type": "residual_connection", "heading": "Residual connections", "sublayer": "Attention"}, "architecture")
def residual_connection(s, p):
    m = _cls("llmanim.normalization.layer_norm:ResidualAnim")(sublayer_label=p["sublayer"], show_formula=p["show_formula"])
    s.fit(m, grow=2.4)
    play(s, m.animate_full())


@block("prenorm_vs_postnorm", "Pre-norm versus post-norm placement of LayerNorm, side by side.",
       [P("sublayer", "str", "Attention", "Name of the sublayer.")],
       {"type": "prenorm_vs_postnorm", "heading": "Where does the norm go?"}, "architecture")
def prenorm_vs_postnorm(s, p):
    m = _cls("llmanim.normalization.layer_norm:PreVsPostNormCompare")(sublayer_label=p["sublayer"])
    s.fit(m, grow=2.4)
    play(s, m.animate_full())


@block("qkv_projection", "The three learned projections that turn each token vector into Query, Key and Value.",
       [P("d_model", "int", 6, "Input width (small numbers draw best).", min=2, max=12),
        P("d_k", "int", 4, "Projected width.", min=2, max=12),
        P("orientation", "str", "horizontal", "Layout.", choices=("horizontal", "vertical"))],
       {"type": "qkv_projection", "heading": "Query, Key, Value"}, "architecture")
def qkv_projection(s, p):
    m = _cls("llmanim.attention.qkv_projection:ThreeProjectionLayout")(
        d_model=p["d_model"], d_k=p["d_k"], orientation=p["orientation"])
    s.fit(m, grow=2.4)
    play(s, m.build_in())
    play(s, m.pulse_all())


@block("multi_head_grid", "Several attention heads running in parallel, each with its own pattern.",
       [P("num_heads", "int", 4, "Number of heads.", min=2, max=8),
        P("tokens", "list[str]", ["the", "cat", "sat", "down"], "Tokens (2-6).")],
       {"type": "multi_head_grid", "heading": "Multi-head attention"}, "architecture")
def multi_head_grid(s, p):
    m = _cls("llmanim.attention.multi_head:MultiHeadGrid")(
        num_heads=p["num_heads"], seq_len=len(p["tokens"]), token_labels=p["tokens"])
    s.fit(m, grow=2.4)
    play(s, m.build_anim())


@cross_check("multi_head_grid")
def _mh_check(d):
    return ["use between 2 and 6 tokens"] if not 2 <= len(d.get("tokens", [])) <= 6 else []


@block("model_overview", "The whole model as one stack: embeddings, N blocks, output head, with data flowing through.",
       [P("n_layers", "int", 12, "Layers.", min=1, max=96),
        P("style", "str", "gpt", "Architecture family.", choices=("gpt", "encoder", "decoder", "encoder_decoder", "bert", "llama")),
        P("show_params", "bool", True, "Show parameter counts.")],
       {"type": "model_overview", "heading": "A GPT-style model", "n_layers": 12}, "architecture")
def model_overview(s, p):
    m = _cls("llmanim.full_model:FullModelOverview")(n_layers=p["n_layers"], style=p["style"], show_params=p["show_params"])
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())
    play(s, m.flow_animation())


@block("architecture_families", "Encoder-only vs decoder-only vs encoder-decoder models, side by side.",
       [P("highlight", "str", "Decoder", "Part of a family name to spotlight at the end.")],
       {"type": "architecture_families", "heading": "Three families", "highlight": "Decoder"}, "architecture")
def architecture_families(s, p):
    m = _cls("llmanim.full_model:ArchitectureSelector")()
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())
    if p["highlight"]:
        play(s, m.highlight_by_name(p["highlight"]))


@block("model_comparison", "A table comparing well-known models (size, context, family).", [],
       {"type": "model_comparison", "heading": "Model zoo"}, "architecture")
def model_comparison(s, p):
    m = _cls("llmanim.full_model:ModelComparisonTable")()
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())


# ═════════════════════════════ embeddings & positions ═════════════════════════
@block("embedding_lookup", "How a token id becomes a vector: a row lookup in the embedding matrix.",
       [P("token", "str", "king", "The token text."),
        P("token_id", "int", 4, "Its id.", min=0, max=500),
        P("vocab_size", "int", 32, "Rows to draw.", min=4, max=64),
        P("d_model", "int", 8, "Vector width.", min=2, max=16)],
       {"type": "embedding_lookup", "heading": "Token to vector"}, "embeddings")
def embedding_lookup(s, p):
    m = _cls("llmanim.embeddings.embedding_lookup:TokenToVectorAnim")(
        token_text=p["token"], token_id=p["token_id"], vocab_size=p["vocab_size"], d_model=p["d_model"])
    s.fit(m, grow=2.4)
    play(s, m.build_animation())


@cross_check("embedding_lookup")
def _emb_check(d):
    return [f"'token_id' ({d['token_id']}) must be smaller than 'vocab_size' ({d['vocab_size']})"] \
        if d.get("token_id", 4) >= d.get("vocab_size", 32) else []


@block("embedding_space", "Words as points in space, with arrows showing analogies like king - man + woman = queen.",
       [P("points", "dict", None, "Optional {token: [x, y]} (x, y between -4 and 4). Default: king, queen, man, woman, prince, princess."),
        P("analogies", "any", [["man", "woman"], ["king", "queen"]], "List of [from, to] token pairs to draw arrows between.")],
       {"type": "embedding_space", "heading": "Meaning has geometry"}, "embeddings")
def embedding_space(s, p):
    kw = {}
    if p["points"]:
        kw = {"tokens": list(p["points"]), "positions": [tuple(v) for v in p["points"].values()]}
    m = _cls("llmanim.embeddings.embedding_lookup:VectorSpaceViz")(**kw)
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())
    for a, b in p["analogies"] or []:
        play(s, m.draw_analogy_arrow(a, b))


@cross_check("embedding_space")
def _space_check(d):
    errs = []
    pts = d.get("points")
    names = set(pts) if pts else {"king", "queen", "man", "woman", "prince", "princess"}
    if pts:
        for k, v in pts.items():
            if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)):
                errs.append(f"point {k!r} must be [x, y]")
    an = d.get("analogies", [])
    if not isinstance(an, list):
        return errs + ["'analogies' must be a list of [from, to] pairs"]
    for pair in an:
        if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair)):
            errs.append("each analogy must be a [from, to] pair of tokens")
        elif not set(pair) <= names:
            errs.append(f"analogy {pair} uses tokens not in the space; available: {sorted(names)}")
    return errs


@block("rope", "Rotary position embeddings: positions become rotations of a 2-D slice of the vector.",
       [P("d_model", "int", 64, "Model width.", min=4, max=4096),
        P("dim_pair", "int", 0, "Which pair of dimensions to draw (0 rotates fastest).", min=0, max=2047)],
       {"type": "rope", "heading": "Rotary position embeddings"}, "embeddings")
def rope(s, p):
    m = _cls("llmanim.embeddings.positional_encoding:RoPERotationAnim")(d_model=p["d_model"], dim_pair=p["dim_pair"])
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())
    play(s, m.highlight_relative())


@block("positional_waves", "Sinusoidal positional encoding as stacked sine waves of different frequencies.",
       [P("d_model", "int", 8, "Width.", min=2, max=64), P("n_waves", "int", 3, "Waves to draw.", min=1, max=6),
        P("seq_len", "int", 10, "Positions.", min=2, max=64)],
       {"type": "positional_waves", "heading": "Sinusoidal positions"}, "embeddings")
def positional_waves(s, p):
    m = _cls("llmanim.embeddings.positional_encoding:SineWaveDisplay")(
        d_model=p["d_model"], n_waves=p["n_waves"], seq_len=p["seq_len"])
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())


@block("positional_matrix", "The full positional-encoding matrix as a heatmap (rows = positions).",
       [P("seq_len", "int", 12, "Positions.", min=2, max=32), P("d_model", "int", 16, "Width.", min=2, max=32)],
       {"type": "positional_matrix", "heading": "Position matrix"}, "embeddings")
def positional_matrix(s, p):
    m = _cls("llmanim.embeddings.positional_encoding:PEMatrix")(seq_len=p["seq_len"], d_model=p["d_model"])
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())


@block("bpe_merge", "One byte-pair-encoding merge step: the most frequent adjacent pair becomes a new token.",
       [P("tokens", "list[str]", ["l", "o", "w", "e", "r"], "Current symbols."),
        P("pair", "list[str]", ["l", "o"], "The adjacent pair to merge."),
        P("pair_freq", "int", 8, "How often the pair occurs in the corpus.", min=1),
        P("step", "int", 1, "Merge number.", min=1)],
       {"type": "bpe_merge", "heading": "Byte-pair encoding"}, "embeddings")
def bpe_merge(s, p):
    a, b = p["pair"]
    out, i, toks = [], 0, p["tokens"]
    while i < len(toks):
        if i + 1 < len(toks) and toks[i] == a and toks[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(toks[i])
            i += 1
    m = _cls("llmanim.tokenization.token_box:BPEStepDisplay")(
        before_tokens=toks, pair_to_merge=(a, b), after_tokens=out, step_number=p["step"], pair_freq=p["pair_freq"])
    m.play_full(s)


@cross_check("bpe_merge")
def _bpe_check(d):
    errs = []
    if len(d.get("pair", [])) != 2:
        return ["'pair' needs exactly two symbols"]
    a, b = d["pair"]
    toks = d.get("tokens", [])
    if not any(x == a and y == b for x, y in zip(toks, toks[1:])):
        errs.append(f"the pair {d['pair']} never appears next to each other in 'tokens' {toks}")
    if not 2 <= len(toks) <= 12:
        errs.append("use between 2 and 12 tokens")
    return errs


# ═════════════════════════════ inference ══════════════════════════════════════
@block("kv_cache", "The KV cache growing one slot per generated token, and why it makes generation fast.",
       [P("tokens", "list[str]", ["The", "cat", "sat", "on", "the"], "Tokens generated one by one (2-10)."),
        P("max_seq_len", "int", None, "Cache slots (default: number of tokens + 2).", min=3, max=24),
        P("show_speed_bar", "bool", True, "Finish with the speed comparison.")],
       {"type": "kv_cache", "heading": "The KV cache"}, "inference")
def kv_cache(s, p):
    n = p["max_seq_len"] or len(p["tokens"]) + 2
    m = _cls("llmanim.output.logits_sampling:KVCacheAnim")(max_seq_len=n, show_speed_bar=p["show_speed_bar"])
    s.fit(m, grow=2.4)
    play(s, m.animate_init())
    for i, t in enumerate(p["tokens"]):
        play(s, m.animate_step(i, t))
    if p["show_speed_bar"]:
        play(s, m.animate_speed_comparison())


@cross_check("kv_cache")
def _kv_check(d):
    n = len(d.get("tokens", []))
    errs = [] if 2 <= n <= 10 else ["use between 2 and 10 tokens"]
    if d.get("max_seq_len") and d["max_seq_len"] < n:
        errs.append(f"'max_seq_len' ({d['max_seq_len']}) is smaller than the number of tokens ({n})")
    return errs


@block("inference_loop", "Autoregressive generation: feed the prompt, then append one predicted token at a time.",
       [P("prompt", "list[str]", ["The", "cat"], "Prompt tokens (1-5)."),
        P("generated", "list[str]", ["sat", "on", "the"], "Tokens the model then generates (1-6)."),
        P("show_kv_cache", "bool", True, "Show the cache alongside.")],
       {"type": "inference_loop", "heading": "Generating text"}, "inference")
def inference_loop(s, p):
    m = _cls("llmanim.full_model:InferenceLoopAnim")(
        prompt_tokens=p["prompt"], generated_tokens=p["generated"],
        max_seq_len=len(p["prompt"]) + len(p["generated"]) + 1, show_kv_cache=p["show_kv_cache"])
    s.fit(m, grow=2.4)
    play(s, m.appear_animation())
    play(s, m.fill_prompt())
    for i in range(len(p["generated"])):
        play(s, m.generate_step(i))


@cross_check("inference_loop")
def _loop_check(d):
    errs = []
    if not 1 <= len(d.get("prompt", [])) <= 5:
        errs.append("use between 1 and 5 prompt tokens")
    if not 1 <= len(d.get("generated", [])) <= 6:
        errs.append("use between 1 and 6 generated tokens")
    return errs


@block("context_window", "A context window filling up with tokens, optionally overflowing.",
       [P("max_tokens", "int", 16, "Window size in slots.", min=4, max=32),
        P("fill", "int", 12, "How many slots to fill.", min=0, max=32),
        P("overflow", "bool", False, "Finish with an overflow warning.")],
       {"type": "context_window", "heading": "The context window"}, "inference")
def context_window(s, p):
    m = _cls("llmanim.tokenization.token_box:ContextWindowBar")(max_tokens=p["max_tokens"])
    s.fit(m, grow=2.4)
    play(s, m.appear())
    m.fill_up_to(min(p["fill"], p["max_tokens"]), s)
    lab = m.show_usage_label()
    if lab is not None:
        s.play(FadeIn(lab))
    if p["overflow"]:
        m.overflow_flash(s)


@cross_check("context_window")
def _ctx_check(d):
    return [f"'fill' ({d['fill']}) cannot exceed 'max_tokens' ({d['max_tokens']})"] \
        if d.get("fill", 12) > d.get("max_tokens", 16) else []
