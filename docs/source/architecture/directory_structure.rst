Directory Structure
===================

Generated from the repository itself. Click a folder to open or close it.

.. tab-set::

   .. tab-item:: Interactive

      .. raw:: html
         :file: ../_visuals/tree.html

   .. tab-item:: Plain text

      .. literalinclude:: ../_visuals/tree.txt
         :language: text

Where things live
-----------------

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Area
     - Role
   * - ``llmanim/base``
     - Shared mobjects (:doc:`../api/base`), animation functions and helpers used by everything else.
   * - ``llmanim/tokenization`` ... ``llmanim/output``
     - One sub-package per stage of the transformer, in the order data flows through a model.
   * - ``llmanim/full_model.py``
     - Whole-model scenes built from the stage packages (:doc:`../api/model`).
   * - ``llmanim/spec``
     - The declarative layer: a registry of block kinds, validation, and the runtime that renders a spec (:doc:`../api/spec`).
   * - ``llmanim/stats``
     - Distribution numerics behind the statistics blocks (:doc:`../api/stats`).
   * - ``llmanim/cli.py``
     - The ``llmanim`` command (:doc:`../api/cli`).
   * - ``examples/`` and ``videos/``
     - Standalone scripts and the GIFs rendered from them (:doc:`../examples`).
