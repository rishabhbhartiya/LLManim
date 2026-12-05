Getting Started
===============

Installation
------------

.. code-block:: bash

   pip install llmanim

From source (for examples and development):

.. code-block:: bash

   git clone https://github.com/rishabhbhartiya/LLManim.git
   cd LLManim
   pip install -e ".[dev]"

.. note::
   The ``examples/`` folder is **not** shipped with ``pip``; clone the repo to use it.

System dependencies
-------------------

Manim needs Cairo, Pango and FFmpeg. LaTeX is only needed for ``MathLabel`` /
``MathTex``-based components.

.. tab-set::

   .. tab-item:: macOS

      .. code-block:: bash

         brew install cairo pango ffmpeg
         brew install --cask mactex

   .. tab-item:: Ubuntu / Debian

      .. code-block:: bash

         sudo apt install libcairo2-dev libpango1.0-dev ffmpeg texlive-full

   .. tab-item:: Windows

      Install `MiKTeX <https://miktex.org>`_, then ``pip install manim llmanim``.

Full guide: `docs.manim.community <https://docs.manim.community/en/stable/installation.html>`_.

LaTeX (optional)
----------------

Without LaTeX, avoid ``MathLabel`` and use plain ``Text``-based components
(``TokenBox``, ``VectorBar``, ``MatrixBox`` ...).

Basic Usage
-----------

.. code-block:: python

   from manim import *
   from llmanim.base.shapes import MatrixBox, VectorBar, TokenBox

   class Demo(Scene):
       def construct(self):
           t = TokenBox("hello", token_id=42)
           self.play(t.pop_in())
           self.play(t.highlight())

.. code-block:: bash

   manim -pql demo.py Demo

Verify the install
------------------

.. code-block:: bash

   python -c "import llmanim, manim; print(llmanim.__name__, manim.__version__)"
