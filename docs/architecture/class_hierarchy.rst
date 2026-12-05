Class Hierarchy
===============

.. note::
   Adjust the base classes below if any component derives from something other
   than Manim's ``VGroup``.

.. mermaid::

   classDiagram
     Mobject <|-- VMobject
     VMobject <|-- VGroup
     VGroup <|-- MatrixBox
     VGroup <|-- VectorBar
     VGroup <|-- TokenBox
     VGroup <|-- LabeledBlock
     VGroup <|-- SoftmaxCurve
     VGroup <|-- MathLabel
     VGroup <|-- ConnectionLine
     TokenBox <|-- SpecialTokenBox
     VGroup <|-- TokenRow
     VGroup <|-- BPESequence
     VGroup <|-- VocabTable
     VGroup <|-- ContextWindowBar
     TokenRow o-- TokenBox : boxes

Base shapes
-----------

.. list-table::
   :header-rows: 1
   :widths: 28 40 32

   * - Class
     - Purpose
     - Key methods
   * - ``MatrixBox(rows, cols)``
     - Grid for weight matrices
     - ``highlight_row``, ``highlight_col``, ``fill_anim``
   * - ``VectorBar(dim, values)``
     - Embedding strip
     - ``pulse``, ``highlight_dim``, ``add_value_labels``
   * - ``TokenBox(text, token_id)``
     - Single token
     - ``highlight``, ``shake``, ``pop_in``, ``pop_out``
   * - ``LabeledBlock(label)``
     - Named block
     - ``highlight``, ``expand_to``
   * - ``SoftmaxCurve(logits)``
     - Probability bars
     - ``set_temperature``, ``show_values``
   * - ``MathLabel(latex)``
     - LaTeX label
     - ``write``, ``unwrite``
   * - ``ConnectionLine(srcs, tgts)``
     - Dense connections
     - ``draw``, ``activate``, ``pulse_all``

Animations are **plain functions**, not classes. Call them inside ``self.play()``.
