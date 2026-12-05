Directory Structure
===================

.. code-block:: text

   LLManim/
   ├── llmanim/                     # installed package
   │   ├── attention/               # QKV projection, scores, output, multi-head
   │   ├── base/                    # shapes.py, animations.py, utils.py
   │   ├── blocks/                  # transformer_block.py
   │   ├── embeddings/              # embedding_lookup.py, positional_encoding.py
   │   ├── feedforward/             # ffn.py
   │   ├── normalization/           # layer_norm.py
   │   ├── output/                  # logits_sampling.py
   │   ├── styles/                  # colors.py, constants.py, fonts.py
   │   ├── tokenization/            # token_box.py
   │   └── full_model.py
   ├── examples/                    # standalone video scripts (not installed)
   ├── videos/                      # output GIFs for all example scenes
   ├── tests/
   ├── docs/                        # this documentation
   ├── pyproject.toml
   └── .readthedocs.yaml

Sub-package map
---------------

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Package
     - Contents
     - Reference
   * - ``base``
     - Shapes, animation functions, helpers
     - :doc:`../api/base`
   * - ``tokenization``
     - ``TokenRow``, ``SpecialTokenBox``, ``BPESequence``, ``VocabTable``, ``ContextWindowBar``
     - :doc:`../api/tokenization`
   * - ``embeddings``
     - Embedding lookup, positional encoding
     - :doc:`../api/embeddings`
   * - ``attention``
     - QKV, scores, output, multi-head
     - :doc:`../api/attention`
   * - ``feedforward`` / ``normalization`` / ``blocks``
     - FFN, LayerNorm, full transformer block
     - :doc:`../api/blocks`
   * - ``output``
     - Logits and sampling
     - :doc:`../api/output`
   * - ``styles``
     - Colours, constants, fonts
     - :doc:`../api/styles`
