# Project structure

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
