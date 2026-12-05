# Pitfalls, honesty rules, and troubleshooting

## 1. YAML traps (they cause most spec errors)

LLManim prints an explanation for each of these, but avoid them up front:

| trap | wrong | right |
|---|---|---|
| a colon followed by a space inside a value | `narration: Three jobs: one, two` | `narration: "Three jobs: one, two."` |
| words YAML turns into true/false | `tokens: [the, cat, on, the, mat]` | `tokens: [the, cat, "on", the, mat]` (also `off`, `yes`, `no`, `y`, `n`) |
| numbers that should be text | `tokens: [year, 2024]` | `tokens: [year, "2024"]` |
| tabs for indentation | (a tab) | two spaces |
| a multi-line code listing | many quoted lines | a block scalar: `code: \|` then indented lines |

**Quote every `narration:` value.** It is the safest habit.

## 2. Reading validation errors

`llmanim validate` (and `scripts/preview.py`) report every problem at once, with the scene number and a hint:

```
scenes[1] (attention): 'weights' is 2x2 but there are 3 tokens (need 3x3)
scenes[3] (distribution): parameter 'sigma' must be > 0
scenes[4] (hypothesis_test): missing required field 'statistic' (num). The observed test statistic.
scenes[0]: unknown scene type 'atention'. Did you mean 'attention' or 'equation'?
```

Fix them all, then run again. For the exact fields, types, defaults and limits of any scene run
`llmanim blocks NAME` (it always matches the installed version; `references/scenes.md` may be older).

## 3. Honesty: scenes that draw made-up data

Several scenes fill in numbers when you do not. That is fine for teaching an idea, but the narration must say so,
and it must never be presented as a measurement. `scripts/preview.py` flags scenes whose narration does not.

| scene | what is invented | make it real by | or say |
|---|---|---|---|
| `logit_lens` (no `probs`/`model`) | the whole probability curve | passing `probs`, or `model` + `text` (needs `llmanim[hf]` and network) | "an illustrative curve" |
| `attention` with `weights: auto` | the attention weights | passing a real matrix, or `model` + `text` | "illustrative weights" |
| `scaling_law` (no `points`) | the points, from an assumed exponent | passing measured `points` | "an illustrative curve" |
| `quantization` | the weights (random); the rounding and memory maths are real | n/a | "sample weights" |
| `regression`, `histogram`, `bayes_update` with `generate` | the data | passing `x`/`y`, `data`, `csv`, `observations` | "simulated data" |
| `sampling`, `speculative_decoding`, `preference_pairs` | tokens, scores, rewards | n/a | "an example" |
| `optimizer_race`, `gradient_descent` | the loss function (a toy bowl) | n/a | "a toy problem" |
| `embedding_space` (no `points`) | the point positions | n/a | "schematic positions" |
| `model_comparison` | figures built into the library, possibly outdated | n/a | check them against current sources |

Rules of thumb:
- **Never invent benchmark numbers, dates, citations or statistics** for `bar_chart`, `line_chart`, `scaling_law`
  points or `model_comparison`. Use figures the user gave you or that you found in a source, and name the source in
  the narration. If you have none, use obvious placeholders and tell the user to replace them.
- **Do not claim a real model did something** unless a scene used `model:`. "A trained model would show..." is honest;
  "GPT-2 attends to..." over invented weights is not.
- Statistics scenes that *simulate* (`clt`, `confidence_interval`) are legitimate demonstrations; say "simulated".

## 4. Visual check: what to look for

Open `contact_sheet.png` from `scripts/preview.py` (it has one frame per scene), then zoom on anything doubtful with
`scripts/frame.py`. Thumbnails hide small-text problems. One component once had unreadable box labels that no
thumbnail showed; a 1080p crop made it obvious.

Check each scene for:
- text that is **faint, clipped, overlapping, or tiny** (zoom in; text under about 12 px at the final size is too small)
- the content **centred** and filling a sensible share of the frame (a tiny diagram in a big empty frame means the
  scene suits the other format)
- the narration caption **not colliding** with the content
- labels that match the story (a scene about "Paris" showing "London" is a spec mistake)
- for `vertical`: wide scenes (see `storyboarding.md`) are small by nature

If something is wrong with a scene you cannot fix by changing its fields, say so plainly and either replace the scene
or tell the user what is off; do not ship it silently.

## 5. Rendering time and long videos

Measured render time as a multiple of the video's length: **low 0.4x, medium 0.7x, high (1080p60) 1.8x.** A single
shell command is limited to about 300 s, so for estimated time above roughly 240 s use the resumable renderer:

```
python scripts/render_long.py parts spec.yaml -q h -o OUT --budget 200   # repeat until it says "all done"
python scripts/render_long.py join  spec.yaml -q h -o OUT                # stitches video, subtitles, chapters
```

`-q` values: `l` 480p15, `m` 720p30, `h` 1080p60, `p` 1440p60, `k` 4K. Default to `l` for previews and `h` (or `m`
for long videos) for the final. Do not offer `k` unless asked: it takes minutes per scene.

## 6. Limits worth knowing

- **No audio.** The video has subtitles (`.srt`) and a transcript (`.txt`), not a voice. If the user wants spoken
  narration they can record it from the transcript or feed it to a text-to-speech tool. Do not promise audio.
- Maths in `equation` is drawn as Unicode text when LaTeX is not installed (for example `QKᵀ/√dₖ`). Colouring part of a
  formula is not supported in that mode.
- `attention`/`logit_lens` with `model:` need `pip install "llmanim[hf]"`, a model download, and usually a GPU-less
  but slow run; in a sandbox without network access they will fail. Use explicit numbers and label them.
- Heatmaps and token rows are limited (for example 20 tokens in `attention`). Validation says so; shorten the text.
- LLManim draws its own visuals only. It does not fetch images, logos or facts.

## 7. Troubleshooting

| symptom | cause and fix |
|---|---|
| `llmanim is not installed` | run `python scripts/setup_env.py` |
| setup says PyPI has no matching version | normal until a new release is published; it installs the bundled wheel |
| `could not parse spec` | a YAML trap above; the message includes a hint |
| `N problem(s)` list | fix every line, re-run; do not render around errors |
| `ffmpeg not found` | `python scripts/setup_env.py` (installs it where it can) or install ffmpeg |
| render stops at ~300 s with no result | use `scripts/render_long.py`, or lower the quality |
| a scene is blank or cut off | zoom with `scripts/frame.py`; shorten text or split the scene; check the format |
| `--only N` out of range | scenes are numbered from 0 |
| image scene says file not found | paths are relative to the **spec file**, not the working directory |
