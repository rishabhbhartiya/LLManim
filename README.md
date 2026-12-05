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

**Use it with Claude:** [download the skill](https://github.com/rishabhbhartiya/LLManim/releases/latest/download/llmanim-video.skill) · [`skills/llmanim-video`](https://github.com/rishabhbhartiya/LLManim/tree/main/skills/llmanim-video)

[Examples](#example-videos) · [Claude skill](#claude-skill) · [Installation](#installation) · [Quick Start](#quick-start) · [Docs](https://llmanim.readthedocs.io/en/latest/) · [Scene types](https://llmanim.readthedocs.io/en/latest/scenes.html) · [Contributing](CONTRIBUTING.md)

</div>

---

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

## Claude skill

[`skills/llmanim-video/`](https://github.com/rishabhbhartiya/LLManim/tree/main/skills/llmanim-video) is an [Agent Skill](https://agentskills.io): it lets Claude (and other
agents that support the format) turn a request such as "animate how attention works" into a rendered explainer
video. It writes the YAML spec from a ready-made recipe, checks it, previews every scene as a contact sheet,
and then renders the video with subtitles and YouTube chapters.

- **claude.ai:** [download `llmanim-video.skill`](https://github.com/rishabhbhartiya/LLManim/releases/latest/download/llmanim-video.skill) (from the [latest release](https://github.com/rishabhbhartiya/LLManim/releases/latest)),
  then Customize → Skills → upload.
- **Claude Code:** copy `skills/llmanim-video/` to `~/.claude/skills/llmanim-video/`.

The skill installs LLManim and Manim on first use, so its sandbox needs access to PyPI.
Release steps: [docs/RELEASING.md](https://github.com/rishabhbhartiya/LLManim/blob/main/docs/RELEASING.md).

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

LLManim ships **55 scene types** (titles, tokens, attention, sampling, charts, statistics, whole transformer blocks, normalisation, embeddings, KV cache, LoRA, quantization, interpretability, code listings and more). Every type with all its fields, defaults and an example is in the **[Scene reference](https://llmanim.readthedocs.io/en/latest/scenes.html)**.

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

---

## Documentation

Full docs: **<https://llmanim.readthedocs.io/en/latest/>**

- [Scene reference](https://llmanim.readthedocs.io/en/latest/scenes.html): every scene type and field for YAML/JSON specs
- [Components](https://llmanim.readthedocs.io/en/latest/components.html): shapes, animations, utilities and tokenization classes for your own Manim scenes
- [Color system](https://llmanim.readthedocs.io/en/latest/colors.html): the colour constants in `llmanim.styles.colors`
- [Project structure](https://llmanim.readthedocs.io/en/latest/structure.html): what lives where in the package
- API reference: generated from the docstrings, linked from the docs home page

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