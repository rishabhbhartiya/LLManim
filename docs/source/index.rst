:sd_hide_title:

LLManim
=======

.. raw:: html

   <div class="ll-hero">
     <img class="ll-logo" src="_static/llmanim-logo.svg" alt="LLManim">
     <p class="ll-tag">Reusable Manim components for LLM &amp; Transformer explanation videos.</p>
     <div class="ll-cta">
       <a class="ll-btn primary" href="getting_started.html">Get started</a>
       <a class="ll-btn" href="https://github.com/rishabhbhartiya/LLManim">GitHub</a>
     </div>
     <div class="ll-badges"><a href="https://pypi.org/project/llmanim/"><img alt="PyPI" src="https://img.shields.io/pypi/v/llmanim?style=flat-square&labelColor=2a2a40&color=7C5CFF"></a><a href="https://pypi.org/project/llmanim/"><img alt="Downloads" src="https://img.shields.io/pypi/dm/llmanim?style=flat-square&labelColor=2a2a40&color=7C5CFF"></a><a href="https://pypi.org/project/llmanim/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/llmanim?style=flat-square&labelColor=2a2a40&color=7C5CFF"></a><a href="https://github.com/rishabhbhartiya/LLManim"><img alt="License" src="https://img.shields.io/github/license/rishabhbhartiya/LLManim?style=flat-square&labelColor=2a2a40&color=7C5CFF"></a><a href="https://github.com/rishabhbhartiya/LLManim"><img alt="Stars" src="https://img.shields.io/github/stars/rishabhbhartiya/LLManim?style=flat-square&labelColor=2a2a40&color=7C5CFF"></a></div>
   </div>

.. grid:: 2 2 4 4
   :gutter: 2

   .. grid-item-card:: Getting Started
      :link: getting_started
      :link-type: doc

      Install, set up LaTeX, render a first scene.

   .. grid-item-card:: Architecture
      :link: architecture/index
      :link-type: doc

      Layout, class hierarchy, execution flow.

   .. grid-item-card:: API Reference
      :link: api/index
      :link-type: doc

      Every module, class and function.

   .. grid-item-card:: Examples
      :link: examples
      :link-type: doc

      Five full videos and minimal recipes.

What is LLManim?
----------------

LLManim is a Manim extension for building **educational videos about Large
Language Models and Transformers**. It ships ready-made mobjects, standalone
animation functions and utilities for tokenization, embeddings, attention
(Q/K/V, scores, multi-head), feed-forward blocks, layer normalization, logits
and sampling, and a complete forward pass.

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

   .. tab-item:: No code (YAML)

      Describe the video as data and render it from the command line.

      .. code-block:: bash

         llmanim list                          # bundled demos
         llmanim demo attention -q h           # render one at 1080p
         llmanim init attention -o video.yaml  # starter spec
         llmanim validate video.yaml           # check without rendering
         llmanim render video.yaml -q h        # mp4 + .srt + transcript

      .. code-block:: yaml

         title: How attention works
         format: landscape        # landscape | vertical | square
         scenes:
           - type: title
             text: How Attention Works
             narration: Attention lets a model decide which words matter for each other.
           - type: tokens
             heading: First, text becomes tokens
             tokens: [the, animal, didn't, cross, the, street]
             highlight: [1]
           - type: sampling
             heading: Then the model picks the next word
             tokens: [Paris, London, Rome, pizza, cat]
             logits: [4.0, 2.6, 2.3, 0.4, -1.0]
             temperature: [1.0, 0.4, 2.0]
             top_k: 3

Watch it in action
------------------

Every clip below is rendered with LLManim (scripts live in ``examples/``).

.. tab-set::

   .. tab-item:: What is a Token?

      .. raw:: html

         <figure class="ll-feature"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/WhatIsAToken.gif" alt="What is a Token?"><figcaption>What is a Token?</figcaption></figure>

      Tokenization basics: text becomes tokens, tokens become IDs. Script: `01_what_is_a_token.py <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/01_what_is_a_token.py>`_

   .. tab-item:: Token Embeddings

      .. raw:: html

         <figure class="ll-feature"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/TokenEmbeddings.gif" alt="Token Embeddings"><figcaption>Token Embeddings</figcaption></figure>

      Embedding lookup: how an ID turns into a vector. Script: `02_token_embeddings.py <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/02_token_embeddings.py>`_

   .. tab-item:: Attention Mechanism

      .. raw:: html

         <figure class="ll-feature"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/AttentionMechanism.gif" alt="Attention Mechanism"><figcaption>Attention Mechanism</figcaption></figure>

      Q, K, V, scores and softmax, step by step. Script: `03_attention_mechanism.py <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/03_attention_mechanism.py>`_

   .. tab-item:: Multi-Head Attention

      .. raw:: html

         <figure class="ll-feature"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/MultiHeadAttention.gif" alt="Multi-Head Attention"><figcaption>Multi-Head Attention</figcaption></figure>

      Several heads attending in parallel, then concatenated. Script: `04_multi_head_attention.py <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/04_multi_head_attention.py>`_

   .. tab-item:: Full Forward Pass

      .. raw:: html

         <figure class="ll-feature"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/FullForwardPass.gif" alt="Full Forward Pass"><figcaption>Full Forward Pass</figcaption></figure>

      Everything together: tokens in, next-token probabilities out. Script: `05_full_forward_pass.py <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/05_full_forward_pass.py>`_


Pipeline at a glance
--------------------

.. raw:: html
   :file: _visuals/pipeline.html

Each stage maps to a sub-package of ``llmanim``; see :doc:`architecture/directory_structure` and :doc:`architecture/execution_flow`.

See the maths
-------------

Static previews of what the components animate. Numbers are seeded demo data.

.. tab-set::

   .. tab-item:: Attention

      .. raw:: html
         :file: _visuals/attention.html

      Causal self-attention weights: each row is a query, each column a key, and
      the dashed cells are masked out.

      .. code-block:: python

         from llmanim.base.utils import make_attention_weights
         from llmanim.base.animations import attention_flow

         weights = make_attention_weights(seq_len=6, n_heads=1)
         self.play(attention_flow(row.boxes, weights))

   .. tab-item:: Softmax & temperature

      .. raw:: html
         :file: _visuals/softmax.html

      Lower temperature sharpens the distribution; higher flattens it.

      .. code-block:: python

         from llmanim.base.shapes import SoftmaxCurve

         sm = SoftmaxCurve([2.0, 1.1, 0.6, 0.1, -0.8])
         self.play(Create(sm))
         self.play(sm.set_temperature(0.5))

   .. tab-item:: Positional encoding

      .. raw:: html
         :file: _visuals/posenc.html

      Sinusoidal positional encoding for 16 positions and 32 dimensions.

      .. code-block:: python

         from llmanim.base.utils import sinusoidal_pe

         pe = sinusoidal_pe(seq_len=16, d_model=32)

.. dropdown:: Colour constants (``llmanim.styles.colors``)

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
