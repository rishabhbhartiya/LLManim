# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Claude skill `skills/llmanim-video/` (also attached to each GitHub release as `llmanim-video.skill`) and
  `docs/RELEASING.md` with the release checklist.

### Changed
- README: examples and the Claude skill come first; the scene-type table, component tables, colour table and project
  tree moved to the docs (Scene reference, Components, Color system, Project structure pages on Read the Docs).

## [0.1.4]

### Added
- `llmanim` command-line tool: `llmanim demo <name>`, `llmanim list`, `llmanim doctor`
  (also `python -m llmanim`).
- Demo videos now ship **inside the wheel** (`llmanim/examples/`), so they work after `pip install`.
- **No-LaTeX mode**: maths is rendered with Pango/Unicode when LaTeX is unavailable
  (`LLMANIM_LATEX=auto|on|off`, `llmanim.set_latex_mode()`), covering `MathTex`, `DecimalNumber`,
  `Integer`, `BarChart` labels and `Brace.get_tex`.
- `Dockerfile` (optional LaTeX), Colab quickstart notebook, and a CI workflow
  (Python 3.9-3.12 matrix, no-LaTeX smoke render, wheel-contents check).
- `TokenRow.boxes` alias for `token_boxes`.
- Tests for the CLI and the no-LaTeX converter, plus a guard that every API name the README documents exists.
- **Declarative video specs.** Describe a video in YAML/JSON and render it with
  `llmanim render spec.yaml` (or `llmanim.spec.render`). Landscape, vertical (9:16) and square output;
  narration drives scene length and is exported as `.srt` subtitles and a `.txt` transcript.
- 16 scene types: `title`, `text`, `bullets`, `equation`, `tokens`, `attention`, `sampling`,
  `bar_chart` (with animated bar races), `line_chart`, and a statistics set: `distribution`, `clt`,
  `histogram` (inline / CSV / generated), `regression`, `hypothesis_test`, `confidence_interval`,
  `bayes_update`.
- Validation that reports every problem at once, with typo suggestions and shape checks, run before
  rendering starts. `llmanim validate`, `llmanim blocks [name]`, `llmanim schema [--markdown]`
  (JSON Schema + a Markdown reference generated from the same registry that validates).
- `llmanim init` with two starter specs (`attention`, `stats`) shipped in the wheel.
- `llmanim.hf`: optional real-model attention (`pip install "llmanim[hf]"`), usable from specs
  (`type: attention`, `model:`) or Python.
- `llmanim.stats`: distribution registry (normal, t, chi2, exponential, uniform, beta, gamma,
  binomial, Poisson) with validated parameters.
- `--only N` to re-render a single scene while iterating.
- **28 new scene types (44 total).** 23 expose the library's existing component set to specs for the
  first time: `transformer_block`, `layer_stack`, `model_overview`, `architecture_families`,
  `model_comparison`, `ffn`, `activation_functions`, `moe_router`, `layer_norm`, `rms_norm`,
  `residual_connection`, `prenorm_vs_postnorm`, `qkv_projection`, `multi_head_grid`,
  `embedding_lookup`, `embedding_space`, `rope`, `positional_waves`, `positional_matrix`, `bpe_merge`,
  `kv_cache`, `inference_loop`, `context_window`. Five are new: `pipeline` (RAG / RLHF / agent loops),
  `lora`, `quantization`, `scaling_law`, `gradient_descent`.
- `llmanim init llm`: a narrated nine-scene tour of how an LLM works.
- `LayerNormBlock.animate_stages()` / `RMSNormBlock.animate_stages()`: the pipeline as stages to play
  one after another.
- `SpecScene.fit(..., grow=)` lets ready-made components scale up to fill the frame.
- **Interpretability scenes:** `logit_lens`, `induction_heads`, `attention_patterns`. `logit_lens` accepts your own
  numbers, an illustrative curve, or a real model (`model:` + `text:`; pure-NumPy core in
  `llmanim.hf.logit_lens_from_hidden`).
- **`code` scene:** syntax-highlighted code (any Pygments language) revealed line by line, with spotlighted ranges and notes.
- **Training and efficiency:** `lr_schedule`, `optimizer_race`, `speculative_decoding`, `flash_attention`.
- **Alignment and data:** `preference_pairs` (RLHF / DPO), `bpe_train` (the real BPE algorithm on your word counts),
  `image` (PNG/JPG with caption).
- **YouTube chapters:** every render with 2+ scenes writes `<title>.chapters.txt`.
- `llmanim init interp`: a narrated interpretability tour.
- YAML errors now explain the two common traps: an unquoted `": "` inside a value, and tab indentation.

### Changed
- **Minimum Python is now 3.9** (3.8 was never actually importable).
- Dropped unused `scipy` from `requirements.txt`.
- New runtime dependencies: `scipy` and `pyyaml` (SciPy was already pulled in by Manim).
- No-LaTeX mode renders `e^{x_i}` as `e^(xᵢ)` instead of a half-converted superscript.
- Spec rendering logs errors only (Manim's harmless notices no longer clutter the output).

### Fixed
- `HeadSplitAnim`, `EmbeddingMatrix` (hence `TokenToVectorAnim`) and `FFNBlock.highlight_compression` (the `ffn` scene): the `d_k` / `d_model` brace labels were set as
  text-mode LaTeX, so an underscore raised `latex error converting to dvi` on machines with a real LaTeX install
  (the no-LaTeX fallback hid it). They now use math mode.
- README Quick Start crashed: colour constants (`TOKEN_COLOR`, `HIGHLIGHT_COLOR`, ...) are now importable
  from `llmanim.styles.colors` as documented (`llmanim.base.shapes` re-exports them).
- Package failed to import on Python 3.8/3.9 (missing `from __future__ import annotations`).
- Version is now single-sourced from `pyproject.toml` (was 0.1.0 / 0.1.2 / 0.1.3 in different places).
- README listed non-existent names (`BPESequence` is `BPEStepDisplay`); corrected.
- `examples/sample.py` used imports that only worked from a source checkout.
- `FFNBlock`, `DimensionExpansionAnim`, `KVCacheAnim` and `TokenToVectorAnim` crashed on construction
  with current Manim (hex strings passed as colours, a palette key that did not exist,
  `Rectangle(corner_radius=)`).
- Font warnings: the font registry named fonts most machines lack, so Manim printed a warning for every
  text object. Each role now resolves to the first *installed* font of a fallback chain.
- `LayerNormBlock.animate_full_pass` raised when played at once; use `animate_stages()`.
- `BPEStepDisplay` raised on current Manim (`Brace.get_text(font_size=...)`).
- `PositionBadges` crashed on construction (`Rectangle(corner_radius=)`); `TokenSelectionAnim` raised
  from an invalid `.animate...run_time()` call, so the "model picks the next token" visual never played.
- `ModelComparisonTable` truncated model names ("GPT-2 Smal"); the first column is now wider.
- `InferenceLoopAnim`'s "Generating token n / N" caption landed on top of the forward-pass box.
- `ArchitectureSelector` text blocks overlapped; separators were sized from frame coordinates.
- Norm blocks pinned their formula to the *frame* top, so scaling them shrank the whole block.
- Cross-field validators now see defaults filled in.
- An unquoted `on` / `yes` / `no` in a YAML token list is now reported with an explanation instead of
  "must be text".
- `TransformerBlockDiagram` / `transformer_block` scene: the "Transformer Block (STYLE)" brace label was never
  revealed but still counted toward the bounding box, so the visible diagram sat off-centre.
- `SubLayerBox`: the text inside the boxes was unreadable. `self.fill_color = ...` collided with Manim's
  `fill_color` property (which recolours every child, so the label took the box colour), and after
  `activate()` the animated rectangle was drawn over the label, hiding about 80% of it. The label now has an
  explicit z-index.
- `qkv_projection`: `self.color` renamed `self.kind_color` (same class of collision; harmless there).

### Tests
- Component sweep: every public component (79) must construct and play all of its parameterless
  animation methods; plus static guards against `Rectangle(corner_radius=)` and `.run_time()` builder calls.
- Pixel-level check that the label stays visible after `appear` / `activate` / `deactivate`; a check that
  everything in the diagram's bounding box is revealed; a static guard against assigning Manim property names
  (`color`, `fill_color`, ...) as attributes in components.

## [0.1.0] - 2024-01-01

### Added
- Initial release
- `MatrixBox`, `VectorBar`, `TokenBox`, `LabeledBlock` base shapes
- `TokenRow`, `SpecialTokenBox`, `BPESequence`, `VocabTable` tokenization components
- Attention mechanism components: QKV projection, attention scores, attention output, multi-head
- Feed-forward network (`ffn.py`) and layer normalization components
- Embedding lookup and sinusoidal positional encoding
- Output logits and sampling visualization
- Full transformer block and `full_model.py`
- Reusable animation functions: `flow_through`, `attention_flow`, `data_flow_arrow`, `highlight_sequence`
- Math utilities: `softmax`, `scaled_dot_product`, `causal_mask`, `sinusoidal_pe`
- Dark theme support via `apply_dark_theme`
- Color system in `llmanim.styles.colors`
- 5 example video scripts covering tokenization → full forward pass