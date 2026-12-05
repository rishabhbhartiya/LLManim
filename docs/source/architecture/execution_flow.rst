Execution Flow
==============

There are three entry points, and they meet at the Manim renderer.

Writing a scene in Python
-------------------------

You write a ``Scene``, build components from ``llmanim`` and animate them with the
functions in ``llmanim.base.animations``.

.. raw:: html
   :file: ../_visuals/flow_scene.html

Rendering a YAML or JSON spec
-----------------------------

``llmanim render video.yaml`` validates the spec first, so a typo fails in
milliseconds with every problem listed, not after a long render. Each scene entry
is looked up in the block registry and run in order, and narration drives both the
pacing and the subtitle files.

.. raw:: html
   :file: ../_visuals/flow_spec.html

.. code-block:: python

   from llmanim.spec import render, validate_spec, load_spec

   spec = load_spec("attention.yaml")
   print(validate_spec(spec))          # list of problems, empty if valid
   result = render("attention.yaml", quality="h")
   print(result.video, result.srt)

The ``llmanim`` command
-----------------------

.. raw:: html
   :file: ../_visuals/flow_cli.html

One forward pass
----------------

What the library animates, stage by stage.

.. raw:: html
   :file: ../_visuals/pipeline.html
