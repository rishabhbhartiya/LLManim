"""
Minimal LLManim example (the README quick start).

Render:
    manim -pql sample.py MyTransformerScene
or, once llmanim is installed:
    llmanim demo sample
"""

from manim import *

from llmanim.base.animations import data_flow_arrow, highlight_sequence
from llmanim.base.shapes import MatrixBox
from llmanim.base.utils import apply_dark_theme
from llmanim.styles.colors import HIGHLIGHT_COLOR, TOKEN_COLOR
from llmanim.tokenization.token_box import TokenRow


class MyTransformerScene(Scene):
    def construct(self):
        apply_dark_theme(self)

        # 1. Show a token sequence
        row = TokenRow(["the", "cat", "sat"], token_ids=[1, 2, 3])
        self.play(row.appear())

        # 2. Show an embedding matrix
        mat = MatrixBox(rows=4, cols=6, color=TOKEN_COLOR).shift(DOWN * 2)
        self.play(mat.fill_anim())

        # 3. Connect them with an animated arrow
        arrow, anim = data_flow_arrow(row, mat, label="embed")
        self.add(arrow)
        self.play(anim)

        # 4. Highlight components
        self.play(highlight_sequence(row.boxes))
        self.play(mat.highlight_row(2))
        self.wait(1)
