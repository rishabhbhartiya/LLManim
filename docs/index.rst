LLManim
=======

.. raw:: html

   <div class="ll-hero">
     <img src="_static/llmanim-logo.svg" alt="LLManim logo">
     <h1>LLManim</h1>
     <p class="tag">Reusable Manim components for LLM &amp; Transformer explanation videos.</p>
     <div class="ll-pills">
       <span class="ll-pill t">Tokens</span><span class="ll-pill e">Embeddings</span>
       <span class="ll-pill a">Attention</span><span class="ll-pill f">Feed-forward</span>
       <span class="ll-pill n">LayerNorm</span><span class="ll-pill o">Logits</span>
     </div>
     <div class="ll-badges">
       <a href="https://pypi.org/project/llmanim/"><img src="https://img.shields.io/pypi/v/llmanim.svg" alt="PyPI"></a>
       <a href="https://pypi.org/project/llmanim/"><img src="https://img.shields.io/pypi/dm/llmanim.svg" alt="Downloads"></a>
       <a href="https://pypi.org/project/llmanim/"><img src="https://img.shields.io/pypi/pyversions/llmanim.svg" alt="Python"></a>
       <a href="https://github.com/rishabhbhartiya/LLManim"><img src="https://img.shields.io/github/license/rishabhbhartiya/LLManim.svg" alt="License"></a>
       <a href="https://github.com/rishabhbhartiya/LLManim"><img src="https://img.shields.io/github/stars/rishabhbhartiya/LLManim.svg?style=social" alt="Stars"></a>
     </div>
   </div>

.. grid:: 2 2 4 4
   :gutter: 2

   .. grid-item-card:: 🚀 Getting Started
      :link: getting_started
      :link-type: doc

      Install, set up LaTeX, render your first scene.

   .. grid-item-card:: 🏗️ Architecture
      :link: architecture/index
      :link-type: doc

      Directory layout, class hierarchy, execution flow.

   .. grid-item-card:: 📚 API Reference
      :link: api/index
      :link-type: doc

      Every module, class and function.

   .. grid-item-card:: 🎬 Examples
      :link: examples
      :link-type: doc

      Five full videos plus minimal recipes.

What is LLManim?
----------------

LLManim is a Manim extension for building **educational videos about Large
Language Models and Transformers**.

It provides pre-built mobjects, standalone animation functions and utilities
for tokenization, embeddings, attention (Q/K/V, scores, multi-head), feed-forward
blocks, layer normalization, logits and sampling, and a complete forward pass.

.. tab-set::

   .. tab-item:: Install

      .. code-block:: bash

         pip install llmanim

   .. tab-item:: Hello, Transformer

      .. code-block:: python

         from manim import *
         from llmanim.base.shapes import MatrixBox
         from llmanim.base.animations import highlight_sequence, data_flow_arrow
         from llmanim.base.utils import apply_dark_theme
         from llmanim.tokenization.token_box import TokenRow
         from llmanim.styles.colors import TOKEN_COLOR

         class Hello(Scene):
             def construct(self):
                 apply_dark_theme(self)
                 row = TokenRow(["the", "cat", "sat"], token_ids=[1, 2, 3])
                 self.play(row.appear())
                 mat = MatrixBox(rows=4, cols=6, color=TOKEN_COLOR).shift(DOWN * 2)
                 self.play(mat.fill_anim())
                 arrow, anim = data_flow_arrow(row, mat, label="embed")
                 self.add(arrow); self.play(anim)
                 self.play(highlight_sequence(row.boxes))

   .. tab-item:: Render

      .. code-block:: bash

         manim -pql my_scene.py Hello    # fast preview
         manim -pqh my_scene.py Hello    # 1080p
         manim -pqk my_scene.py Hello    # 4K

Pipeline at a glance
--------------------

.. mermaid::

   flowchart LR
     A[Tokens]:::t --> B[Embeddings<br/>+ Positional]:::e
     B --> C[Attention<br/>Q · K · V]:::a
     C --> D[Add & Norm]:::n
     D --> E[Feed-Forward]:::f
     E --> F[Add & Norm]:::n
     F --> G[Logits]:::o
     G --> H[Sampling]:::o
     classDef t fill:#4CAF50,color:#fff,stroke:none
     classDef e fill:#2196F3,color:#fff,stroke:none
     classDef a fill:#9C27B0,color:#fff,stroke:none
     classDef n fill:#00BCD4,color:#fff,stroke:none
     classDef f fill:#FF9800,color:#fff,stroke:none
     classDef o fill:#F44336,color:#fff,stroke:none

Every stage above has a matching sub-package in ``llmanim`` and a colour
constant in :doc:`api/styles`.

Colour system
-------------

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Constant
     - Hex
     - Used for
   * - ``TOKEN_COLOR``
     - ``#4CAF50``
     - Tokens, raw input
   * - ``EMBEDDING_COLOR``
     - ``#2196F3``
     - Embeddings, weight matrices
   * - ``ATTENTION_COLOR``
     - ``#9C27B0``
     - Attention mechanisms
   * - ``FFN_COLOR``
     - ``#FF9800``
     - Feed-forward networks
   * - ``NORM_COLOR``
     - ``#00BCD4``
     - Layer normalization
   * - ``OUTPUT_COLOR``
     - ``#F44336``
     - Output logits
   * - ``QUERY_COLOR`` / ``KEY_COLOR`` / ``VALUE_COLOR``
     - ``#E91E63`` / ``#3F51B5`` / ``#009688``
     - Q, K, V vectors
   * - ``HIGHLIGHT_COLOR``
     - ``#FFEB3B``
     - Highlights, focus

.. toctree::
   :maxdepth: 2
   :caption: Documentation
   :hidden:

   getting_started
   architecture/index
   api/index
   api_conventions
   examples
