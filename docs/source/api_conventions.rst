API conventions
===============

Animations are functions
------------------------

Everything in ``llmanim.base.animations`` is a standalone function that returns an
animation, or a ``(mobject, animation)`` pair. Call it inside ``self.play()``.

.. code-block:: python

   arrow, anim = data_flow_arrow(row, mat, label="embed")
   self.add(arrow)
   self.play(anim)

Method animations
-----------------

Components expose methods that return animations: ``row.appear()``, ``mat.fill_anim()``,
``token.pop_in()``, ``vec.pulse()``.

Colours
-------

Import colours from ``llmanim.styles.colors`` instead of hard-coding hex values, so scenes
stay visually consistent. Scene-wide numbers (timing, layout, sizes) live in
``llmanim.styles.constants``.

Utilities
---------

``llmanim.base.utils`` holds pure helpers. The math ones (``softmax``, ``scaled_dot_product``,
``causal_mask``, ``sinusoidal_pe``) work on NumPy arrays. Only ``apply_dark_theme`` touches a scene.

Demo data
---------

``make_token_sequence`` and ``make_attention_weights`` generate placeholder data for teaching
scenes. Swap in real values when you have them, or use ``llmanim.hf`` to pull real attention
from a Hugging Face model.

Specs
-----

Spec blocks are declared once with the ``@block`` decorator in ``llmanim.spec``. Validation,
the JSON Schema and the Markdown reference are all generated from that registry, so
``llmanim blocks`` always lists what is really available.
