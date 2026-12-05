---
name: llmanim-video
description: Make narrated explainer videos (mp4 plus subtitles and YouTube chapters) about LLMs, transformers, machine learning and statistics from a short YAML description, using the LLManim library. It has ready-made animated scenes for attention heatmaps, transformer blocks, KV cache, LoRA, quantization, RLHF/DPO, tokenization and BPE, logit lens, induction heads, code walkthroughs, optimizers, scaling laws, distributions, hypothesis tests, confidence intervals, bar-chart races and more. Use this whenever the user wants a video, animation, animated explainer, visual walkthrough, YouTube Short, Reel or TikTok about an AI, ML or statistics concept, or says things like "animate how attention works", "explain X with a video", "turn this into a video", "3Blue1Brown style", or asks to animate data. Use it even if they never mention LLManim or Manim, and also to edit or re-render an existing LLManim .yaml spec.
---

# LLManim video

You describe a video as YAML. LLManim lays it out, animates it, paces each scene to its narration, and writes the
video, subtitles (`.srt`), a transcript, and YouTube chapters. You never write Manim code.

The scripts below live in this skill's `scripts/` folder; run them from the skill directory (or give their full path).

## Workflow

**1. Set up (once per session).**
```
python scripts/setup_env.py
```
It installs ffmpeg, Cairo and Pango if missing, and LLManim >= 0.1.4 from PyPI (so the sandbox needs PyPI access). It is safe to re-run. If it fails, show the user the error and stop.

**2. Understand the request, then decide; do not interrogate.**
You need a topic and a rough audience. Assume a curious technical beginner, `landscape`, 60-90 seconds, unless told
otherwise. State your assumptions in the final message. Ask a question only when the answer changes the video a lot
(for example the user wants a data story but gave no numbers, or the topic is genuinely ambiguous).

**3. Storyboard.** Read `references/storyboarding.md`: structure, pacing, narration style, which scene fits which
concept, which scenes suit vertical video. Start from a recipe when one fits:

| recipe (`assets/recipes/`) | about | length | format |
|---|---|---|---|
| `kv_cache_explained` | why generation gets cheaper with a cache | ~20 s | landscape |
| `vertical_short_transformer` | attention, block, next word | ~30 s | **vertical** |
| `finetune_and_shrink` | LoRA + quantization | ~30 s | landscape |
| `rag_explained` | retrieval-augmented generation | ~30 s | landscape |
| `inference_speed` | KV cache, speculative decoding, FlashAttention | ~35 s | landscape |
| `alignment_rlhf_dpo` | RLHF and DPO | ~35 s | landscape |
| `tokenization_bpe` | tokens, real BPE merges, context window | ~45 s | landscape |
| `training_dynamics` | learning rate, optimizers, schedules, scaling | ~45 s | landscape |
| `stats_inference` | t distribution, CIs, p-values, Bayes | ~50 s | landscape |
| `data_story_bar_race` | a general data story (placeholder numbers!) | ~25 s | landscape |

`llmanim init attention|stats|llm|interp` writes four longer narrated starters (60-90 s). Copy a recipe, then change
it: swap scenes, rewrite the narration, adjust the fields.

**4. Write the spec** to a working folder (for example `/home/claude/work/<slug>.yaml`). For the exact fields of a
scene run `llmanim blocks NAME` (always matches the installed version); `references/scenes.md` is the full list.
`llmanim blocks` alone lists every scene type.

**5. Preview and look at it.**
```
python scripts/preview.py work/my_video.yaml                 # validate, render low quality, contact sheet
python scripts/preview.py work/my_video.yaml --only 3        # iterate on one scene (0-based)
python scripts/preview.py work/my_video.yaml --format vertical
```
It lists every validation problem at once (fix them all), renders at 480p, and writes `preview_out/contact_sheet.png`
with one frame per scene. **Open that image and check every tile.** Then zoom on anything with small text:
```
python scripts/frame.py preview_out/<title>.mp4 --at 12.5 --crop 0.2,0.1,0.8,0.9 --zoom 2 -o zoom.png
```
Thumbnails hide faint, clipped or overlapping text; a zoomed frame does not. See `references/pitfalls.md` section 4
for the checklist. Fix what you see and preview again. Read the "before you finish" notes it prints: they flag scenes
that use made-up data without saying so.

**6. Final render.** Write straight into the outputs folder:
```
llmanim render work/my_video.yaml -q h -o /mnt/user-data/outputs/<slug>          # 1080p
llmanim render work/my_video.yaml -q h -f vertical -o /mnt/user-data/outputs/<slug>
```
Time is about 1.8x the video length at `-q h`. If the estimate exceeds ~240 s, a single command will be cut off at
~300 s: use `python scripts/render_long.py parts ... ` repeatedly, then `join` (see `references/pitfalls.md` section 5).

**7. Deliver.** Present the `.mp4`, the `.srt`, the `.chapters.txt` and the `.yaml` spec (so the user can edit and
re-render). In Claude.ai use `present_files`; elsewhere give the paths. Keep the message short: what the video shows,
its length and format, your assumptions, any illustrative data you used and how the narration labels it, and that
there is no audio track (the transcript is in the `.txt`).

## A spec, in full

```yaml
title: How attention works          # also the file name
format: landscape                    # landscape | vertical | square
scenes:
  - type: title
    text: How Attention Works
    subtitle: Why transformers look at every word
    narration: "Attention lets a model decide which words matter for each other."

  - type: attention
    heading: Who does "it" look at?
    tokens: [the, animal, didn't, cross, it]
    weights:
      - [1.00, 0.00, 0.00, 0.00, 0.00]
      - [0.30, 0.70, 0.00, 0.00, 0.00]
      - [0.10, 0.50, 0.40, 0.00, 0.00]
      - [0.10, 0.30, 0.20, 0.40, 0.00]
      - [0.05, 0.80, 0.05, 0.02, 0.08]
    query: 4
    narration: "Each row shows where one token looks. These weights are an illustrative example."
```
Every scene accepts `heading` (title at the top), `narration` (subtitle; also sets how long the scene lasts) and
`hold` (extra seconds at the end).

## Scenes at a glance

- **core:** `title` `text` `bullets` `equation` `image` (a PNG/JPG, path relative to the spec) `code` (syntax-highlighted, with spotlighted line ranges)
- **tokens and embeddings:** `tokens` `bpe_merge` `bpe_train` `embedding_lookup` `embedding_space` `rope` `positional_waves` `positional_matrix`
- **attention and architecture:** `attention` `qkv_projection` `multi_head_grid` `transformer_block` `layer_stack` `model_overview` `architecture_families` `model_comparison` `ffn` `activation_functions` `moe_router` `layer_norm` `rms_norm` `residual_connection` `prenorm_vs_postnorm`
- **inference:** `sampling` `inference_loop` `kv_cache` `context_window` `speculative_decoding` `flash_attention`
- **fine-tuning, alignment, training:** `lora` `quantization` `preference_pairs` `pipeline` (any staged flow, optional loop) `gradient_descent` `optimizer_race` `lr_schedule` `scaling_law`
- **interpretability:** `logit_lens` `induction_heads` `attention_patterns`
- **statistics and data:** `distribution` `clt` `histogram` `regression` `hypothesis_test` `confidence_interval` `bayes_update` `bar_chart` (animated races) `line_chart`

## Rules, and why

- **Quote every `narration:`**, and quote words like `"on"`, `"yes"`, `"2024"` in lists. YAML otherwise turns them into
  booleans or numbers, or breaks on a colon. (`references/pitfalls.md` section 1.)
- **Narration is the script.** About 2.6 words per second, 15-35 words per scene, one idea each, conversational,
  pointing at what is on screen. Scenes shorter than their narration do not exist: LLManim stretches the scene.
- **Be honest about data.** Many scenes invent numbers when you give none (`attention` with `weights: auto`,
  `logit_lens`, `scaling_law`, `quantization`, anything with `generate`, the optimizer scenes, `sampling`, ...). Either
  supply real data, or say "illustrative", "toy example" or "simulated" in the narration. Never invent benchmark
  figures, dates, citations or statistics for charts or tables: use what the user gave you or a source you can name,
  otherwise use clearly marked placeholders and tell the user. Never claim a real model produced something unless a
  scene used `model:`. The preview script flags the cases it can detect; the judgement is yours.
- **Match scenes to the format.** Wide scenes (`kv_cache`, `pipeline`, `flash_attention`, `speculative_decoding`,
  `ffn`) suit landscape; tall or square ones (`attention`, `transformer_block`, `logit_lens`, `bullets`, `text`) suit
  vertical. A short must stay under 60 s.
- **Look before you render the final.** A render that finishes is not a video that is right. Open the contact sheet
  and zoom where text is small.
- **Fix, do not hide.** If a scene cannot be made to look right, change or drop it and tell the user, rather than
  shipping a broken frame.

## What this cannot do

No voice or audio (the `.srt` and `.txt` are there for recording or text-to-speech). No fetching of images, logos or
facts. Real-model scenes (`model:`) need the optional `llmanim[hf]` extras and a model download, which usually is not
available in a sandbox. LaTeX is optional: formulas fall back to Unicode text.

## Files

- `scripts/setup_env.py` install and verify · `scripts/preview.py` validate, low-quality render, contact sheet, lint
- `scripts/frame.py` full-resolution frame or crop · `scripts/contact_sheet.py` standalone sheet
- `scripts/render_long.py` resumable render for long videos · `assets/recipes/*.yaml` starting specs
- `references/storyboarding.md` plan the video · `references/pitfalls.md` traps, honesty table, troubleshooting
- `references/scenes.md` every scene and field
