"""
Real-model attention for LLManim scenes (optional).

Install the extras first::

    pip install "llmanim[hf]"

Then either use it from a spec (``{"type": "attention", "model": "gpt2", "text": "..."}``)
or from Python::

    from llmanim.hf import attention_from_model
    tokens, weights = attention_from_model("gpt2", "The animal didn't cross the street because it")

``attention_from_outputs`` does the tensor handling without importing torch/transformers, so it
also works with attention arrays you computed yourself (any framework).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np

_CACHE: Dict[tuple, Tuple[List[str], np.ndarray]] = {}

INSTALL_HINT = ('Real-model attention needs the optional dependencies: '
                'pip install "llmanim[hf]"  (installs transformers + torch)')


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):          # torch tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def clean_token(t: str) -> str:
    """Make sub-word markers readable: 'Ġcat' -> 'cat', '▁the' -> 'the', '##ing' -> 'ing'."""
    for mark in ("Ġ", "▁", "##"):
        if t.startswith(mark) and len(t) > len(mark):
            t = t[len(mark):]
    return t.replace("Ċ", "\\n")


def attention_from_outputs(tokens: Sequence[str], attentions: Sequence[Any], layer: int = -1,
                           head: Union[int, str] = "mean") -> Tuple[List[str], np.ndarray]:
    """
    Pick one attention matrix out of a model's ``attentions`` output.

    ``attentions`` is a sequence with one entry per layer, each shaped
    ``[batch, heads, seq, seq]`` (or ``[heads, seq, seq]``). Returns
    ``(clean_tokens, matrix[seq, seq])``.
    """
    if not len(attentions):
        raise ValueError("the model returned no attentions (was output_attentions=True set?)")
    n_layers = len(attentions)
    if not -n_layers <= layer < n_layers:
        raise ValueError(f"layer {layer} is out of range; the model has {n_layers} layers")
    a = _to_numpy(attentions[layer])
    if a.ndim == 4:
        a = a[0]
    if a.ndim != 3:
        raise ValueError(f"expected attention of shape [heads, seq, seq]; got {list(a.shape)}")
    if head == "mean":
        m = a.mean(axis=0)
    elif isinstance(head, int) and not isinstance(head, bool):
        if not -a.shape[0] <= head < a.shape[0]:
            raise ValueError(f"head {head} is out of range; this layer has {a.shape[0]} heads")
        m = a[head]
    else:
        raise ValueError("head must be an integer or 'mean'")
    toks = [clean_token(t) for t in tokens]
    if m.shape[0] != len(toks):
        raise ValueError(f"{len(toks)} tokens but the attention matrix is {m.shape[0]}x{m.shape[1]}")
    return toks, m


def attention_from_model(model_name: str, text: str, layer: int = -1,
                         head: Union[int, str] = "mean") -> Tuple[List[str], np.ndarray]:
    """Run *text* through a Hugging Face model and return ``(tokens, attention matrix)``."""
    key = (model_name, text, layer, head)
    if key in _CACHE:
        return _CACHE[key]
    try:
        import torch  # noqa: F401
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(INSTALL_HINT) from exc
    tok = AutoTokenizer.from_pretrained(model_name)
    try:
        model = AutoModel.from_pretrained(model_name, output_attentions=True, attn_implementation="eager")
    except TypeError:  # older transformers without attn_implementation
        model = AutoModel.from_pretrained(model_name, output_attentions=True)
    model.eval()
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc)
    tokens = tok.convert_ids_to_tokens(enc["input_ids"][0])
    result = attention_from_outputs(tokens, out.attentions, layer=layer, head=head)
    _CACHE[key] = result
    return result


def token_ids(model_name: str, text: str) -> Tuple[List[str], List[int]]:
    """Tokenise with a real tokenizer: returns ``(tokens, ids)`` for the ``tokens`` scene."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(INSTALL_HINT) from exc
    tok = AutoTokenizer.from_pretrained(model_name)
    ids = tok(text)["input_ids"]
    return [clean_token(t) for t in tok.convert_ids_to_tokens(ids)], list(ids)


# ───────────────────────────── logit lens ─────────────────────────────────────
def logit_lens_from_hidden(hidden_states: Sequence[Any], unembed: Any, candidate_ids: Sequence[int],
                           final_norm: Any = None, position: int = -1) -> np.ndarray:
    """
    The *logit lens*: decode each layer's residual stream as if it were the final one.

    ``hidden_states``  one entry per layer, shaped ``[batch, seq, d]`` (or ``[seq, d]``)
    ``unembed``        the output embedding matrix, ``[vocab, d]``
    ``candidate_ids``  vocabulary ids of the tokens to track
    ``final_norm``     optional function applied to each hidden vector first (the model's last LayerNorm)

    Returns ``probs[layer, candidate]``: the softmax over the *whole* vocabulary, restricted to the
    candidates (so rows need not sum to 1). Pure NumPy: works with any framework's arrays.
    """
    W = _to_numpy(unembed)
    ids = list(candidate_ids)
    rows = []
    for h in hidden_states:
        h = _to_numpy(h)
        v = h[0, position] if h.ndim == 3 else h[position]
        if final_norm is not None:
            v = _to_numpy(final_norm(v))
        logits = W @ v
        logits = logits - logits.max()
        p = np.exp(logits)
        p /= p.sum()
        rows.append(p[ids])
    return np.asarray(rows)


_LENS_CACHE: Dict[tuple, Tuple[List[str], np.ndarray]] = {}


def logit_lens_from_model(model_name: str, text: str, candidates: Sequence[str]) -> Tuple[List[str], np.ndarray]:
    """
    Run *text* through a Hugging Face causal LM and return ``(candidates, probs[layer, candidate])``.

    Each candidate must be a single token (a leading space is tried automatically, as in GPT-style
    vocabularies). Needs ``pip install "llmanim[hf]"``.
    """
    key = (model_name, text, tuple(candidates))
    if key in _LENS_CACHE:
        return _LENS_CACHE[key]
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(INSTALL_HINT) from exc
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, output_hidden_states=True)
    model.eval()
    ids = []
    for c in candidates:
        for variant in (" " + c, c):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
                break
        else:
            raise ValueError(f"candidate {c!r} is not a single token in this model's vocabulary")
    with torch.no_grad():
        out = model(**tok(text, return_tensors="pt"))
    norm = None
    for path in ("transformer.ln_f", "model.norm", "gpt_neox.final_layer_norm", "model.decoder.final_layer_norm"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            norm = obj
            break
        except AttributeError:
            continue
    if norm is None:
        raise ValueError("could not find this model's final LayerNorm; use logit_lens_from_hidden instead")

    def apply_norm(v):
        with torch.no_grad():
            return norm(torch.as_tensor(v, dtype=next(model.parameters()).dtype))

    probs = logit_lens_from_hidden(out.hidden_states, model.get_output_embeddings().weight, ids, final_norm=apply_norm)
    result = (list(candidates), probs)
    _LENS_CACHE[key] = result
    return result
