<div align="center">

<img src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/llmanim.svg" alt="LLManim" width="680" />


**Reusable Manim components for creating LLM and Transformer explanation videos.**

[![PyPI version](https://img.shields.io/pypi/v/llmanim.svg)](https://pypi.org/project/llmanim/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/llmanim?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/llmanim)
[![Documentation Status](https://readthedocs.org/projects/llmanim/badge/?version=latest)](https://llmanim.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/rishabhbhartiya/LLManim/blob/main/LICENSE)

A Python library of pre-built visual components, animations, and utilities for creating educational videos about Large Language Models and Transformer architectures using [Manim](https://www.manim.community/).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rishabhbhartiya/LLManim/blob/main/notebooks/LLManim_quickstart.ipynb)

**Try it in 30 seconds, no LaTeX needed:**

```bash
pip install llmanim
llmanim doctor              # checks ffmpeg / Pango / Manim and says how to fix anything missing
llmanim demo attention      # renders the attention-mechanism video (480p)
```

Or install nothing: [open the Colab notebook](https://colab.research.google.com/github/rishabhbhartiya/LLManim/blob/main/notebooks/LLManim_quickstart.ipynb) or use [Docker](#docker).

[Installation](#installation) · [Quick Start](#quick-start) · [Components](#components) · [Examples](#example-videos) · [Contributing](CONTRIBUTING.md)

</div>

---

## Installation

```bash
pip install llmanim
```

### Prerequisites

Manim needs a few system libraries. **LaTeX is optional** (see [No-LaTeX mode](#no-latex-mode)).

```bash
# macOS
brew install cairo pango pkg-config ffmpeg

# Ubuntu / Debian
sudo apt install libcairo2-dev libpango1.0-dev pkg-config python3-dev ffmpeg

# Windows
winget install ffmpeg      # then: pip install llmanim
```

Run `llmanim doctor` any time to see what is missing and the exact command to fix it.
Python **3.9+** is required. Full Manim guide: [docs.manim.community](https://docs.manim.community/en/stable/installation.html)

### No-LaTeX mode

Installing LaTeX is the biggest hurdle with Manim, so LLManim does not require it. If `latex`
and `dvisvgm` are not found, formulas are converted to Unicode and drawn with Pango
(for example `\frac{QK^T}{\sqrt{d_k}}` is drawn as `QKᵀ/√dₖ`). This works for every component,
including `MathTex`, `DecimalNumber` and `BarChart` labels.

```bash
LLMANIM_LATEX=auto   # default: use LaTeX if installed, otherwise fall back
LLMANIM_LATEX=off    # always use the fallback
LLMANIM_LATEX=on     # never fall back
```

Or in code: `llmanim.set_latex_mode("off")`. For true typeset maths install LaTeX
(`texlive-latex-extra texlive-fonts-extra texlive-science dvisvgm` on Debian/Ubuntu).
Limitation: colouring only *part* of a formula (`set_color_by_tex`) needs real LaTeX.

### Docker

```bash
docker build -t llmanim .                            # lean image, no LaTeX
docker build -t llmanim --build-arg WITH_LATEX=1 .   # with LaTeX
docker run --rm -v "$PWD/out:/work/llmanim_output" llmanim demo attention
```

### Install from source

```bash
git clone https://github.com/rishabhbhartiya/LLManim.git
cd LLManim
pip install -e ".[dev]"
```

---

## Quick Start

```python
from manim import *
from llmanim.base.shapes import MatrixBox, VectorBar, TokenBox
from llmanim.base.animations import highlight_sequence, data_flow_arrow
from llmanim.base.utils import apply_dark_theme, make_attention_weights
from llmanim.tokenization.token_box import TokenRow
from llmanim.styles.colors import TOKEN_COLOR, HIGHLIGHT_COLOR

class MyTransformerScene(Scene):
    def construct(self):
        apply_dark_theme(self)

        # 1. Show a token sequence
        row = TokenRow(["the", "cat", "sat"], token_ids=[1, 2, 3])
        self.play(row.appear())

        # 2. Show an embedding matrix
        mat = MatrixBox(rows=4, cols=6, color=TOKEN_COLOR).shift(DOWN * 2)
        self.play(mat.fill_anim())

        # 3. Connect them with an animated arrow
        arrow, anim = data_flow_arrow(row, mat, label="embed")
        self.add(arrow)
        self.play(anim)

        # 4. Highlight components
        self.play(highlight_sequence(row.boxes))
        self.play(mat.highlight_row(2))
        self.wait(1)
```

Render it:

```bash
manim -pql my_scene.py MyTransformerScene   # fast preview
manim -pqh my_scene.py MyTransformerScene   # 1080p final
```

This exact snippet is bundled too: `llmanim demo sample`.

---

## Describe a video in YAML

You do not have to write Manim code. Describe the video as data and LLManim lays it out,
animates it, paces it to your narration, and exports subtitles:

```yaml
# attention.yaml
title: How attention works
scenes:
  - type: title
    text: How Attention Works
    narration: Attention lets a model decide which words matter for each other.

  - type: attention
    heading: Who does "it" look at?
    tokens: [the, animal, didn't, cross, it]
    weights: auto            # or a matrix, or a real model (see below)
    query: 4
    narration: The word it puts most of its attention on animal.

  - type: hypothesis_test
    statistic: 2.3
    alpha: 0.05
```

```bash
llmanim init attention            # writes a starter spec you can edit (also: stats, llm, interp)
llmanim validate attention.yaml   # checks it and lists every problem at once
llmanim render attention.yaml -q h                 # 1080p mp4 + .srt subtitles + .txt transcript
llmanim render attention.yaml -f vertical          # 9:16 for Shorts / Reels / TikTok
llmanim render attention.yaml --only 2             # re-render just one scene while iterating
```

Every video gets `<title>.mp4`, `<title>.srt`, `<title>.txt` and `<title>.chapters.txt` (paste it into a YouTube description) in `llmanim_output/`. A scene lasts
at least as long as its `narration` takes to read, and the same spec renders as `landscape`,
`vertical` or `square`. Python users can call `llmanim.spec.render(spec_or_path, quality="h")`.

### Scene types

| group | `type` | what it shows |
|---|---|---|
| core | `title` `text` `bullets` `equation` | cards, key statements, bullet reveals, formulas (including step-by-step morphs) |
| llm | `tokens` | token boxes with sequential highlights |
| llm | `attention` | attention heatmap that reveals row by row and calls out what a token attends to |
| llm | `sampling` | how **temperature, top-k and top-p** reshape next-token probabilities |
| data | `bar_chart` `line_chart` | static charts, and animated **bar races** (`values` as frames + `sort: true`) |
| stats | `distribution` | normal, t, chi2, exponential, uniform, beta, gamma, binomial, Poisson; parameter sweeps; shaded probabilities |
| stats | `clt` | central limit theorem: sample means converge to a bell curve |
| stats | `histogram` | the same data with more bins; data inline, from a **CSV column**, or generated |
| stats | `regression` | least-squares fit with residuals and R² |
| stats | `hypothesis_test` | z / t test: rejection region, observed statistic, p-value, verdict |
| stats | `confidence_interval` | "what 95% confident really means": many intervals, how many capture the truth |
| stats | `bayes_update` | a Beta prior sharpening into a posterior as coin flips arrive |
| architecture | `transformer_block` `layer_stack` `model_overview` | one block with residual arcs, N stacked layers, the whole model with data flowing through |
| architecture | `ffn` `activation_functions` `moe_router` | feed-forward expansion and compression, ReLU/GELU/SiLU curves, mixture-of-experts routing |
| architecture | `layer_norm` `rms_norm` `residual_connection` `prenorm_vs_postnorm` | normalisation step by step, skip connections, where the norm goes |
| architecture | `qkv_projection` `multi_head_grid` `architecture_families` `model_comparison` | Q/K/V projections, parallel heads, encoder vs decoder families, a model-zoo table |
| embeddings | `embedding_lookup` `embedding_space` `rope` `positional_waves` `positional_matrix` `bpe_merge` | token to vector, word analogies as arrows, rotary and sinusoidal positions, one BPE merge |
| inference | `kv_cache` `inference_loop` `context_window` | the cache filling slot by slot, autoregressive generation, a context window filling up |
| llm | `pipeline` | any flow of steps with an optional loop: RAG, RLHF, agent loops, training pipelines |
| llm | `lora` `quantization` `scaling_law` `gradient_descent` | LoRA with the real parameter savings, rounding onto a bit grid with memory bars, power-law scaling, learning-rate effects |
| interpretability | `logit_lens` `induction_heads` `attention_patterns` | decode every layer to watch an answer emerge, the two-head circuit behind in-context copying, what different heads specialise in |
| code | `code` | syntax-highlighted listing that appears line by line, then spotlights line ranges with notes (any Pygments language) |
| training | `lr_schedule` `optimizer_race` | warmup + cosine/linear/step decay, SGD vs momentum vs Adam on a ravine |
| inference | `speculative_decoding` `flash_attention` | a draft model's guesses verified in one pass, tiled attention that never stores the N×N matrix |
| alignment | `preference_pairs` | RLHF / DPO: chosen vs rejected answers and what each recipe does with them |
| llm | `bpe_train` | the real byte-pair-encoding algorithm run on your word counts, merge by merge |
| core | `image` | any PNG/JPG (logo, diagram, screenshot) scaled to fit, with a caption |

```bash
llmanim blocks                    # list scene types
llmanim blocks hypothesis_test    # every field, its type, default, and an example
llmanim schema --markdown         # complete reference (paste it into an LLM prompt or skill)
llmanim schema > llmanim.schema.json   # JSON Schema: editor autocomplete, tool/function calling
```

Specs are validated *before* anything renders, and the messages are written to be fixed in one
pass, for you or for an LLM that wrote the spec:

```
scenes[0]: unknown scene type 'atention'. Did you mean 'attention' or 'equation'?
scenes[1] (attention): 'weights' is 2x2 but there are 3 tokens (need 3x3)
scenes[3] (distribution): parameter 'sigma' must be > 0
scenes[4] (hypothesis_test): missing required field 'statistic' (num). The observed test statistic.
```

### YAML tips

Two YAML rules trip up almost everyone writing narration and token lists; LLManim explains both in its error messages:

- **Quote text that contains `: `** (colon + space): `narration: "Three jobs: one, two, three."`
- **Quote words YAML treats as booleans or numbers** in lists: `tokens: [the, cat, "on", "2024"]` (unquoted `on`, `off`, `yes`, `no` become true/false)

### Real model attention (optional)

```bash
pip install "llmanim[hf]"        # transformers + torch
```

```yaml
  - type: attention
    model: gpt2                  # any Hugging Face model that exposes attentions
    text: The animal didn't cross the street because it was tired
    layer: -1
    head: mean                   # or a head index
```

or from Python: `from llmanim.hf import attention_from_model` / `attention_from_outputs(tokens, attentions)`
(the latter works with attention arrays from any framework and needs no extra dependencies).
Keep texts to 20 tokens or fewer so the heatmap stays legible. `type: logit_lens` accepts `model:` too (a causal LM with a recognisable final norm: GPT-2, LLaMA-style, GPT-NeoX, OPT).

## Example Videos

Five complete video scripts ship **inside the package** (`llmanim/examples/`), so they work straight after `pip install`:

| # | `llmanim demo ...` | Scene | Topic |
|---|------|-------|-------|
| 1 | `token` | `WhatIsAToken` | Tokenization basics |
| 2 | `embeddings` | `TokenEmbeddings` | Embedding lookup |
| 3 | `attention` | `AttentionMechanism` | Q, K, V & softmax |
| 4 | `multihead` | `MultiHeadAttention` | Multiple attention heads |
| 5 | `forward` | `FullForwardPass` | Complete forward pass |

### Video 1 — What is a Token?

<img src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/WhatIsAToken.gif" alt="What is a Token?" width="720" />

### Video 2 — Token Embeddings

<img src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/TokenEmbeddings.gif" alt="Token Embeddings" width="720" />

### Video 3 — Attention Mechanism

<img src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/AttentionMechanism.gif" alt="Attention Mechanism" width="720" />

### Video 4 — Multi-Head Attention

<img src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/MultiHeadAttention.gif" alt="Multi-Head Attention" width="720" />

### Video 5 — Full Forward Pass

<img src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/FullForwardPass.gif" alt="Full Transformer Forward Pass" width="720" />

```bash
llmanim list                      # show all bundled demos
llmanim demo attention            # 480p preview (default)
llmanim demo forward -q h         # 1080p   (l=480p m=720p h=1080p p=2k k=4k)
llmanim demo token --no-latex     # force the no-LaTeX renderer
llmanim demo attention -p         # open the video when finished
```

The scripts are plain Manim scenes: copy one and run `manim -pqh <file>.py <Scene>` to edit freely.

---

## Components

### Base Shapes — `llmanim.base.shapes`

| Class | Description | Key Methods |
|-------|-------------|-------------|
| `MatrixBox(rows, cols)` | Colored grid for weight matrices | `.highlight_row(r)`, `.highlight_col(c)`, `.fill_anim()` |
| `VectorBar(dim, values)` | Colored strip for embedding vectors | `.pulse()`, `.highlight_dim(i)`, `.add_value_labels()` |
| `TokenBox(text, token_id)` | Rounded rectangle for a single token | `.highlight()`, `.shake()` (see note under Tokenization) |
| `LabeledBlock(label)` | Named rectangular block | `.highlight()`, `.expand_to(mob)` |
| `SoftmaxCurve(logits)` | Probability bar chart | `.set_temperature(T)`, `.show_values()` |
| `MathLabel(latex)` | LaTeX equation label | `.write()`, `.unwrite()` |
| `ConnectionLine(srcs, tgts)` | Fully connected layer lines | `.draw()`, `.activate(i,j)`, `.pulse_all()` |

### Animations — `llmanim.base.animations`

| Function | Description |
|----------|-------------|
| `flow_through(mob, path)` | Animate an object along a path |
| `matrix_multiply_anim(A, B, C, scene)` | Step-by-step matrix multiplication |
| `highlight_sequence(boxes)` | Flash boxes one by one |
| `attention_flow(tokens, weights)` | Weighted attention arrows between tokens |
| `data_flow_arrow(A, B, label)` | Animated labeled arrow between mobjects |
| `equation_reveal(terms, scene)` | Build an equation term by term |
| `pulse_glow(mob)` | Expanding glow effect |
| `zoom_into(mob, scene)` | Zoom in and back out |
| `forward_pass_pulse(blocks)` | Light pulse travelling through layers |

### Utilities — `llmanim.base.utils`

| Function | Description |
|----------|-------------|
| `softmax(x, temperature)` | Numerically stable softmax |
| `scaled_dot_product(Q, K, V, mask)` | Full attention computation |
| `causal_mask(seq_len)` | Upper-triangular causal mask |
| `sinusoidal_pe(seq_len, d_model)` | Sinusoidal positional encoding |
| `make_attention_weights(seq_len, n_heads)` | Generate demo attention weights |
| `make_token_sequence(words)` | Create a demo token sequence |
| `value_to_color(v)` | Map a float to a Manim color |
| `attention_palette(weights)` | Color palette from attention weights |
| `apply_dark_theme(scene)` | Set dark background on a Scene |

### Tokenization — `llmanim.tokenization.token_box`

| Class | Description |
|-------|-------------|
| `TokenRow(tokens, token_ids)` | A horizontal row of token boxes |
| `TokenBox(text, token_id)` | Individual token visualization |
| `SpecialTokenBox(text)` | Special tokens like `[CLS]`, `[SEP]` |
| `BPEStepDisplay` | Step-by-step byte-pair-encoding merges |
| `VocabTable` | Vocabulary lookup table |
| `ContextWindowBar` | Context window capacity indicator |
| `TokenSplitAnimation` | A word splitting into sub-word tokens |
| `TokenIDMapping` | Token to integer-ID lookup |

> **Note:** there are two `TokenBox` classes. `llmanim.tokenization.token_box.TokenBox` adds
> `.pop_in()` / `.pop_out()`; `llmanim.base.shapes.TokenBox` is the lighter variant.

---

## Color System

All colors are in `llmanim.styles.colors`:

| Constant | Hex | Used for |
|----------|-----|----------|
| `TOKEN_COLOR` | `#4CAF50` | Tokens, raw input |
| `EMBEDDING_COLOR` | `#2196F3` | Embeddings, weight matrices |
| `ATTENTION_COLOR` | `#9C27B0` | Attention mechanisms |
| `FFN_COLOR` | `#FF9800` | Feed-forward networks |
| `NORM_COLOR` | `#00BCD4` | Layer normalization |
| `OUTPUT_COLOR` | `#F44336` | Output logits |
| `QUERY_COLOR` | `#E91E63` | Query (Q) vectors |
| `KEY_COLOR` | `#3F51B5` | Key (K) vectors |
| `VALUE_COLOR` | `#009688` | Value (V) vectors |
| `HIGHLIGHT_COLOR` | `#FFEB3B` | Highlights, focus |
| `DIM_COLOR` | `#555555` | Dimmed / background elements |

---

## Project Structure

```
LLManim/
├── llmanim/           # Installed package (import as llmanim)
│   ├── attention/               # QKV projection, scores, output, multi-head
│   ├── base/                    # shapes.py, animations.py, utils.py, tex.py (no-LaTeX mode)
│   ├── blocks/                  # transformer_block.py
│   ├── embeddings/              # embedding_lookup.py, positional_encoding.py
│   ├── feedforward/             # ffn.py
│   ├── normalization/           # layer_norm.py
│   ├── output/                  # logits_sampling.py
│   ├── styles/                  # colors.py, constants.py, fonts.py
│   ├── tokenization/            # token_box.py
│   ├── cli.py                   # the `llmanim` command (demo / list / doctor / render / validate / schema / blocks / init)
│   ├── spec/                    # YAML/JSON video specs: registry, validation, schema, runtime, scene blocks
│   ├── specs/                   # starter specs (attention.yaml, stats.yaml) shipped in the wheel
│   ├── stats/                   # distribution registry (SciPy) behind the stats scenes
│   ├── hf.py                    # optional real-model attention (Hugging Face)
│   ├── examples/                # demo videos, shipped in the wheel
│   └── full_model.py
├── notebooks/                   # Colab quickstart
├── Dockerfile
├── videos/                      # Output GIFs for all example scenes
└── tests/
```

---

## Video Production Workflow

1. **Plan** — write your script outline and narration
2. **Import** — pick components from `llmanim`
3. **Sketch** — plan scene layout on paper
4. **Code** — build scenes incrementally, preview with `-pql`
5. **Render** — final export with `-pqh` or `-pqk`
6. **Voiceover** — record audio to match animation timing
7. **Edit** — combine in your video editor of choice

---

## Claude skill

[`skills/llmanim-video/`](skills/llmanim-video) is an [Agent Skill](https://agentskills.io): it lets Claude (and other
agents that support the format) turn a request such as "animate how attention works" into a rendered explainer
video. It writes the YAML spec from a ready-made recipe, checks it, previews every scene as a contact sheet,
and then renders the video with subtitles and YouTube chapters.

- **claude.ai:** download `llmanim-video.skill` from the [latest release](https://github.com/rishabhbhartiya/LLManim/releases/latest),
  then Customize → Skills → upload.
- **Claude Code:** copy `skills/llmanim-video/` to `~/.claude/skills/llmanim-video/`.

The skill installs LLManim and Manim on first use, so its sandbox needs access to PyPI.
Release steps: [docs/RELEASING.md](docs/RELEASING.md).

---

## Contributing

Contributions are welcome — new components, bug fixes, example videos, or docs improvements.
See [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

---

## License

[MIT](https://github.com/rishabhbhartiya/LLManim/blob/main/LICENSE) © [Rishabh Bhartiya](https://github.com/rishabhbhartiya)

---

<div align="center">
Built with <a href="https://www.manim.community/">Manim Community Edition</a>
</div>