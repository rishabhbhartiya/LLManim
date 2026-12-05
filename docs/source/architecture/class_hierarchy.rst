Class Hierarchy
===============

LLManim components are Manim mobjects. Almost every class derives from
``VGroup``, and every scene derives from ``Scene``. The diagrams below are
generated from the source code, so they list the real classes.

.. raw:: html

   <div class="ll-legend">
     <span><i class="v"></i>VGroup subclass</span>
     <span><i class="c"></i>Scene subclass</span>
     <span><i class="a"></i>plain or data class</span>
     <span><i class="n"></i>Manim or stdlib base</span>
     <span><i class="d"></i>private (leading underscore)</span>
   </div>

Core Object Hierarchy
---------------------

.. raw:: html
   :file: ../_visuals/hier_core.html

Base Shapes
-----------

.. raw:: html
   :file: ../_visuals/hier_base.html

.. dropdown:: Shape reference

   .. raw:: html
      :file: ../_visuals/tbl_base.html

Tokenization
------------

.. raw:: html
   :file: ../_visuals/hier_token.html

.. dropdown:: Class reference

   .. raw:: html
      :file: ../_visuals/tbl_token.html

Embeddings
----------

.. raw:: html
   :file: ../_visuals/hier_embed.html

.. dropdown:: Class reference

   .. raw:: html
      :file: ../_visuals/tbl_embed.html

Attention
---------

.. raw:: html
   :file: ../_visuals/hier_attn.html

.. dropdown:: Class reference

   .. raw:: html
      :file: ../_visuals/tbl_attn.html

Blocks and Full Model
---------------------

.. raw:: html
   :file: ../_visuals/hier_blocks.html

.. dropdown:: Class reference

   .. raw:: html
      :file: ../_visuals/tbl_blocks.html

Feed-forward, Normalization and Output
--------------------------------------

.. raw:: html
   :file: ../_visuals/hier_ffn.html

.. dropdown:: Class reference

   .. raw:: html
      :file: ../_visuals/tbl_ffn.html

Spec, CLI and Data Types
------------------------

The declarative layer is mostly functions. These are its classes: block
definitions and parameters, the render result, the spec scene and the error type.

.. raw:: html
   :file: ../_visuals/hier_spec.html
