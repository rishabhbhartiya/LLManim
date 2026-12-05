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

Five complete video scripts live in ``examples/``. Clone the repository to run them;
they are not installed with ``pip``.

.. code-block:: bash

   git clone https://github.com/rishabhbhartiya/LLManim.git
   cd LLManim

Video 1: What is a Token?
^^^^^^^^^^^^^^^^^^^^^^^^^

.. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/WhatIsAToken.gif
   :alt: What is a Token?
   :width: 100%

``manim -pql examples/01_what_is_a_token.py WhatIsAToken``

Video 2: Token Embeddings
^^^^^^^^^^^^^^^^^^^^^^^^^

.. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/TokenEmbeddings.gif
   :alt: Token Embeddings
   :width: 100%

``manim -pql examples/02_token_embeddings.py TokenEmbeddings``

Video 3: Attention Mechanism
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/AttentionMechanism.gif
   :alt: Attention Mechanism
   :width: 100%

``manim -pql examples/03_attention_mechanism.py AttentionMechanism``

Video 4: Multi-Head Attention
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/MultiHeadAttention.gif
   :alt: Multi-Head Attention
   :width: 100%

``manim -pql examples/04_multi_head_attention.py MultiHeadAttention``

Video 5: Full Forward Pass
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. image:: https://raw.githubusercontent.com/rishabhbhartiya/LLManim/main/videos/FullForwardPass.gif
   :alt: Full Forward Pass
   :width: 100%

``manim -pql examples/05_full_forward_pass.py FullForwardPass``

Spec videos (no code)
-----------------------

Describe a video as YAML and render it with the ``llmanim`` command. This is the bundled
``attention.yaml`` starter:

.. code-block:: bash

   llmanim init attention -o attention.yaml
   llmanim render attention.yaml -q h

.. code-block:: yaml

   title: How attention works
   format: landscape        # landscape | vertical | square
   scenes:
     - type: title
       text: How Attention Works
       subtitle: Why transformers can look at every word at once
       narration: Attention is the idea that lets a language model decide which words matter for each other.

     - type: tokens
       heading: First, text becomes tokens
       tokens: [the, animal, didn't, cross, the, street, because, it, was, tired]
       highlight: [7]

     - type: sampling
       heading: Then the model picks the next word
       tokens: [Paris, London, Rome, pizza, cat]
       logits: [4.0, 2.6, 2.3, 0.4, -1.0]
       temperature: [1.0, 0.4, 2.0]
       top_k: 3

Other starter specs: ``stats``, ``llm`` and ``interp`` (``llmanim init <name>``).
