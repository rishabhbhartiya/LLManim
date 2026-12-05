LLManim
=======

Reusable Manim components for creating LLM and Transformer explanation videos.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   scenes
   components
   colors
   structure

Installation
------------

.. code-block:: bash

   pip install llmanim
   llmanim doctor            # checks your setup and explains how to fix anything missing

Quick start
-----------

.. code-block:: bash

   llmanim list              # bundled demo videos
   llmanim demo attention    # render one (480p); add -q h for 1080p

.. code-block:: python

   from manim import *
   from llmanim.base.utils import apply_dark_theme
   from llmanim.tokenization.token_box import TokenRow

   class MyScene(Scene):
       def construct(self):
           apply_dark_theme(self)
           row = TokenRow(["the", "cat", "sat"], token_ids=[1, 2, 3])
           self.play(row.appear())

No-LaTeX mode
-------------

LaTeX is optional. When ``latex`` / ``dvisvgm`` are missing, LLManim renders maths as Unicode
text via Pango (for example ``QKᵀ/√dₖ``). Control it with the ``LLMANIM_LATEX`` environment
variable (``auto``, ``on``, ``off``) or ``llmanim.set_latex_mode()``.

Reference
---------

.. autosummary::
   :toctree: generated
   :recursive:

   llmanim.base.shapes
   llmanim.base.animations
   llmanim.base.utils
   llmanim.attention
   llmanim.blocks
   llmanim.embeddings
   llmanim.feedforward
   llmanim.normalization
   llmanim.output
   llmanim.styles
   llmanim.tokenization
   llmanim.spec
   llmanim.stats
   llmanim.hf
