Execution Flow
==============

Python scene
------------

.. figure:: ../_static/diagrams/flow_scene.svg
   :align: left

   Rendering a hand-written Manim scene

1. Subclass ``Scene`` and implement ``construct()``.
2. Call ``apply_dark_theme(self)``, then build components from ``llmanim``.
3. Animate with component methods or with the functions in ``llmanim.base.animations``.
4. Render with ``manim -pql|-pqh|-pqk file.py SceneName``.

YAML spec
---------

.. figure:: ../_static/diagrams/flow_spec.svg
   :align: left

   Rendering a YAML or JSON video spec

``llmanim render video.yaml`` validates the whole spec first, so a mistake is reported
with every problem listed before any rendering starts. Each scene entry is then looked up in
the block registry and run in order; narration sets the pacing and produces the subtitle files.

.. code-block:: python

   from llmanim.spec import load_spec, validate_spec, render

   spec = load_spec("attention.yaml")
   print(validate_spec(spec))              # list of problems, empty if valid
   result = render("attention.yaml", quality="h")
   print(result.video, result.srt)

Command line
------------

.. figure:: ../_static/diagrams/flow_cli.svg
   :align: left

   The llmanim command
