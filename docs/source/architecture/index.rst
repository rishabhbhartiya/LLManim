Architecture
============

LLManim has two ways in. You can write a **Manim scene in Python** and compose
components yourself, or describe a video in **YAML/JSON** and let the spec
runtime build the scene. Both end up in the same Manim renderer.

.. grid:: 1 1 3 3
   :gutter: 2

   .. grid-item-card:: Directory Structure
      :link: directory_structure
      :link-type: doc

      An interactive tree of the real repository, with one line per file.

   .. grid-item-card:: Class Hierarchy
      :link: class_hierarchy
      :link-type: doc

      Every class, drawn from the source code, grouped by package.

   .. grid-item-card:: Execution Flow
      :link: execution_flow
      :link-type: doc

      Python scene, YAML spec and the ``llmanim`` command, step by step.

.. toctree::
   :maxdepth: 1
   :hidden:

   directory_structure
   class_hierarchy
   execution_flow
