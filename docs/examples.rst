Examples
========

Minimal scenes
--------------

.. code-block:: python

   from manim import *
   from llmanim.base.shapes import SoftmaxCurve
   from llmanim.base.utils import apply_dark_theme

   class SoftmaxDemo(Scene):
       def construct(self):
           apply_dark_theme(self)
           sm = SoftmaxCurve([2.0, 1.0, 0.1])
           self.play(Create(sm))
           self.play(sm.set_temperature(0.5))
           self.wait()

Gallery
-------

Five complete videos live in ``examples/`` (clone the repo).

.. list-table::
   :header-rows: 1
   :widths: 5 38 24 33

   * - #
     - File
     - Scene
     - Topic
   * - 1
     - ``01_what_is_a_token.py``
     - ``WhatIsAToken``
     - Tokenization basics
   * - 2
     - ``02_token_embeddings.py``
     - ``TokenEmbeddings``
     - Embedding lookup
   * - 3
     - ``03_attention_mechanism.py``
     - ``AttentionMechanism``
     - Q, K, V & softmax
   * - 4
     - ``04_multi_head_attention.py``
     - ``MultiHeadAttention``
     - Multiple heads
   * - 5
     - ``05_full_forward_pass.py``
     - ``FullForwardPass``
     - Complete forward pass

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: What is a Token?

      .. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/WhatIsAToken.gif

   .. grid-item-card:: Token Embeddings

      .. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/TokenEmbeddings.gif

   .. grid-item-card:: Attention Mechanism

      .. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/AttentionMechanism.gif

   .. grid-item-card:: Multi-Head Attention

      .. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/MultiHeadAttention.gif

   .. grid-item-card:: Full Forward Pass

      .. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/FullForwardPass.gif

Render
------

.. code-block:: bash

   manim -pql examples/01_what_is_a_token.py WhatIsAToken
   manim -pqh examples/05_full_forward_pass.py FullForwardPass
   manim -pqk examples/05_full_forward_pass.py FullForwardPass
