# Storyboarding an explainer

Read this when planning the scenes for a video. It covers structure, pacing, narration style, which scenes fit
which topic, and which formats suit which scenes.

## Start from one sentence

Write down: **"After this video the viewer can ___."** (e.g. "say why a KV cache makes generation cheaper").
Every scene must serve that sentence. If a scene is merely interesting, cut it: short videos get finished.

## The shape that works

| beat | job | typical scene | time |
|---|---|---|---|
| hook | name the question or the surprise | `title` with a narrated question | 5-8 s |
| intuition | the idea in plain words, one picture | `tokens`, `embedding_space`, `pipeline`, `text` | 8-12 s |
| mechanism | how it actually works | the topic's core scene (see map below) | 10-20 s |
| formula or code | only if it sharpens the idea | `equation`, `code` | 8-15 s |
| consequence | why it matters, trade-offs | `bullets`, `bar_chart`, `line_chart` | 8-12 s |
| takeaway | the one sentence to remember | `text` or `bullets` | 5-8 s |

Not every video needs every beat. A 30 s short is hook + mechanism + takeaway.

## Length and scene count

A scene lasts as long as its narration takes to read (about **2.6 words per second**) plus a short pause, and never
less than the animation itself. So:

| target | scenes | words of narration in total | format |
|---|---|---|---|
| short (YouTube Short / Reel / TikTok), under 60 s | 3-5 | 60-130 | `vertical` |
| standard explainer, 1-2 min | 6-9 | 150-300 | `landscape` |
| deep dive, 3-5 min | 12-20 | 400-750 | `landscape` |

Beyond about 2.5 minutes at high quality, render with `scripts/render_long.py` (see SKILL.md).

## Narration that works

- **One idea per scene**, 15-35 words (6-13 seconds). If you need more, split the scene.
- **Point at the screen.** "Notice the highlighted row" beats a description of something the viewer cannot see yet.
- **Define a term the first time it appears**, in a few words, before using it.
- **Do not read what is on screen.** Say what it *means*. Numbers on screen need not be recited.
- **Conversational.** Contractions are fine. Short sentences. No "In this video we will explore".
- **Say what the made-up data is** whenever a scene uses built-in or invented numbers (see `pitfalls.md`).
- Quote the narration in YAML (`narration: "..."`); narration often contains colons and commas.

Headings: at most six words, naming the idea ("Words look at each other"), not the topic ("Attention").

## Which scene for which concept

| concept | scenes (usually in this order) |
|---|---|
| tokenization, BPE | `tokens`, `bpe_train`, `context_window`, `embedding_lookup` |
| embeddings | `embedding_lookup`, `embedding_space`, `rope`, `positional_waves` |
| attention | `attention`, `qkv_projection`, `multi_head_grid`, `equation`, `code` |
| the transformer block | `transformer_block`, `layer_norm` or `rms_norm`, `residual_connection`, `ffn`, `layer_stack`, `model_overview` |
| mixture of experts | `moe_router` |
| generating text | `sampling`, `inference_loop`, `kv_cache` |
| making inference fast | `kv_cache`, `speculative_decoding`, `flash_attention` |
| fine-tuning and compression | `lora`, `quantization` |
| alignment | `pipeline` (the RLHF stages), `preference_pairs` |
| training | `gradient_descent`, `optimizer_race`, `lr_schedule`, `scaling_law`, `line_chart` |
| retrieval / RAG, agents, any staged flow | `pipeline`, `embedding_space`, `code` |
| interpretability | `attention_patterns`, `induction_heads`, `logit_lens`, `code` |
| probability and statistics | `distribution`, `clt`, `histogram`, `confidence_interval`, `hypothesis_test`, `regression`, `bayes_update` |
| comparing numbers, trends, rankings | `bar_chart` (race with `sort: true`), `line_chart` |
| a logo, a figure made elsewhere | `image` |

Use `code` when a few lines say it better than a diagram, and `equation` only when the formula is the point.

## Formats

- **`landscape`** (default, 16:9): everything works. Best for wide scenes: `kv_cache`, `pipeline`, `flash_attention`,
  `speculative_decoding`, `ffn`, `induction_heads`, horizontal `bar_chart`.
- **`vertical`** (9:16, for Shorts / Reels / TikTok): choose scenes that are square or tall. They fill the frame:
  `attention`, `transformer_block`, `layer_stack`, `model_overview`, `logit_lens`, `bullets`, `text`, `title`,
  `code` (keep lines short), vertical `bar_chart`. Wide scenes render small in a tall frame: keep them out of shorts,
  or accept small text and check it with `scripts/frame.py`.
- **`square`** (1:1): a good compromise for feeds; most scenes fit.

Keep a vertical short under 60 seconds: `scripts/preview.py` warns when it is longer.

## A worked storyboard

*Promise: the viewer can say why attention lets "it" find "animal".* Format landscape, about 75 s.

1. `title` "How attention works". Hook: "How does a model know what 'it' refers to?" (8 s)
2. `tokens` the sentence, highlight "it". "The model reads tokens. This one needs context." (8 s)
3. `attention` with real or clearly labelled illustrative weights, `query` on "it". "Each row shows where one token looks." (14 s)
4. `equation` softmax(QKᵀ/√d)V. "Behind the picture: compare queries with keys, softmax, mix values." (10 s)
5. `code` the five-line function with spotlights on the three key lines. (16 s)
6. `bullets` three takeaways. (8 s)
