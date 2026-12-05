API Conventions
===============

Animations are functions
------------------------

Everything in ``llmanim.base.animations`` is a standalone function that returns
an animation (or ``(mobject, animation)``); call it inside ``self.play()``.

.. code-block:: python

   arrow, anim = data_flow_arrow(row, mat, label="embed")
   self.add(arrow)
   self.play(anim)

Method-style animations
-----------------------

Components expose animation-returning methods: ``row.appear()``,
``mat.fill_anim()``, ``token.pop_in()``, ``vec.pulse()``.

Colours
-------

Always import from ``llmanim.styles.colors`` instead of hard-coding hex values, so
scenes stay visually consistent.

Utilities are pure
------------------

``llmanim.base.utils`` contains no Manim scene logic except ``apply_dark_theme``;
math helpers (``softmax``, ``scaled_dot_product``, ``causal_mask``,
``sinusoidal_pe``) work on NumPy arrays.

Demo data
---------

``make_token_sequence`` and ``make_attention_weights`` generate placeholder data for
teaching scenes. Swap in real weights when you have them.
