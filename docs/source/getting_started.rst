Getting Started
===============

Installation
------------

.. code-block:: bash

   pip install llmanim

From source, which also gives you the ``examples/`` folder:

.. code-block:: bash

   git clone https://github.com/rishabhbhartiya/LLManim.git
   cd LLManim
   pip install -e ".[dev]"

Manim needs Cairo, Pango and FFmpeg:

.. code-block:: bash

   # macOS
   brew install cairo pango ffmpeg

   # Ubuntu / Debian
   sudo apt install libcairo2-dev libpango1.0-dev ffmpeg

LaTeX (optional)
----------------

LaTeX is only needed for true typeset equations (``MathLabel`` and ``MathTex``).
Without it, LLManim renders math with its own Pango/Unicode fallback.

.. code-block:: bash

   brew install --cask mactex                      # macOS
   sudo apt install texlive-full                   # Ubuntu / Debian

   llmanim doctor                                  # check ffmpeg, LaTeX, Pango, Manim
   llmanim demo attention --no-latex               # force the no-LaTeX renderer

Basic Usage
-----------

.. code-block:: python

   from manim import *
   from llmanim.base.shapes import MatrixBox
   from llmanim.base.animations import highlight_sequence, data_flow_arrow
   from llmanim.base.utils import apply_dark_theme
   from llmanim.tokenization.token_box import TokenRow
   from llmanim.styles.colors import TOKEN_COLOR

   class MyTransformerScene(Scene):
       def construct(self):
           apply_dark_theme(self)

           row = TokenRow(["the", "cat", "sat"], token_ids=[1, 2, 3])
           self.play(row.appear())

           mat = MatrixBox(rows=4, cols=6, color=TOKEN_COLOR).shift(DOWN * 2)
           self.play(mat.fill_anim())

           arrow, anim = data_flow_arrow(row, mat, label="embed")
           self.add(arrow)
           self.play(anim)

           self.play(highlight_sequence(row.boxes))
           self.wait(1)

.. code-block:: bash

   manim -pql my_scene.py MyTransformerScene   # fast preview
   manim -pqh my_scene.py MyTransformerScene   # 1080p

Or skip Python and describe the video in YAML:

.. code-block:: bash

   llmanim init attention -o video.yaml
   llmanim render video.yaml -q h
