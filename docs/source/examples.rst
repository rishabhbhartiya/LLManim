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

Video gallery
-------------

Five complete videos live in ``examples/``. Clone the repo to run them; they are not installed with ``pip``.

.. code-block:: bash

   git clone https://github.com/rishabhbhartiya/LLManim.git && cd LLManim
   manim -pql examples/01_what_is_a_token.py WhatIsAToken      # preview
   manim -pqh examples/05_full_forward_pass.py FullForwardPass  # 1080p
   manim -pqk examples/05_full_forward_pass.py FullForwardPass  # 4K

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: 1. What is a Token?
      :footer: ``manim -pql examples/01_what_is_a_token.py WhatIsAToken``

      .. raw:: html

         <figure class="ll-vid"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/WhatIsAToken.gif" alt="What is a Token?"><figcaption>What is a Token?</figcaption></figure>

      Tokenization basics: text becomes tokens, tokens become IDs.

      `View script <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/01_what_is_a_token.py>`_

   .. grid-item-card:: 2. Token Embeddings
      :footer: ``manim -pql examples/02_token_embeddings.py TokenEmbeddings``

      .. raw:: html

         <figure class="ll-vid"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/TokenEmbeddings.gif" alt="Token Embeddings"><figcaption>Token Embeddings</figcaption></figure>

      Embedding lookup: how an ID turns into a vector.

      `View script <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/02_token_embeddings.py>`_

   .. grid-item-card:: 3. Attention Mechanism
      :footer: ``manim -pql examples/03_attention_mechanism.py AttentionMechanism``

      .. raw:: html

         <figure class="ll-vid"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/AttentionMechanism.gif" alt="Attention Mechanism"><figcaption>Attention Mechanism</figcaption></figure>

      Q, K, V, scores and softmax, step by step.

      `View script <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/03_attention_mechanism.py>`_

   .. grid-item-card:: 4. Multi-Head Attention
      :footer: ``manim -pql examples/04_multi_head_attention.py MultiHeadAttention``

      .. raw:: html

         <figure class="ll-vid"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/MultiHeadAttention.gif" alt="Multi-Head Attention"><figcaption>Multi-Head Attention</figcaption></figure>

      Several heads attending in parallel, then concatenated.

      `View script <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/04_multi_head_attention.py>`_

   .. grid-item-card:: 5. Full Forward Pass
      :footer: ``manim -pql examples/05_full_forward_pass.py FullForwardPass``

      .. raw:: html

         <figure class="ll-vid"><img loading="lazy" src="https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/FullForwardPass.gif" alt="Full Forward Pass"><figcaption>Full Forward Pass</figcaption></figure>

      Everything together: tokens in, next-token probabilities out.

      `View script <https://github.com/rishabhbhartiya/LLManim/blob/main/examples/05_full_forward_pass.py>`_

Video production workflow
-------------------------

Plan → Import → Sketch → Code → Render → Voiceover → Edit.
