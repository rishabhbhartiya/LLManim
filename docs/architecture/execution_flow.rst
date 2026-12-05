Execution Flow
==============

.. mermaid::

   sequenceDiagram
     participant U as Your Scene
     participant S as llmanim.styles
     participant B as llmanim.base
     participant C as Components
     participant M as Manim renderer
     U->>B: apply_dark_theme(self)
     B->>S: load colours / fonts
     U->>C: build TokenRow, MatrixBox, ...
     C->>B: use shapes + utils
     U->>B: data_flow_arrow / highlight_sequence
     B-->>U: (mobject, animation)
     U->>M: self.play(animation)
     M-->>U: frames → mp4 / gif

Typical scene lifecycle
-----------------------

1. **Theme**: ``apply_dark_theme(self)``.
2. **Build**: instantiate components (``TokenRow``, ``MatrixBox``, ``VectorBar`` ...).
3. **Compute**: demo data via ``make_attention_weights``, ``sinusoidal_pe``, ``softmax``.
4. **Animate**: ``self.play(component.method())`` or ``self.play(function(...))``.
5. **Render**: ``manim -pql|-pqh|-pqk file.py Scene``.

Video production workflow
-------------------------

Plan → Import → Sketch → Code → Render → Voiceover → Edit.
