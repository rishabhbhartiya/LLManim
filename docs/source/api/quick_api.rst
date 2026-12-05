Quick API
=========

Shapes (``llmanim.base.shapes``)
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Class
     - Description
     - Key methods
   * - ``MatrixBox(rows, cols)``
     - Coloured grid for weight matrices
     - ``highlight_row``, ``highlight_col``, ``fill_anim``
   * - ``VectorBar(dim, values)``
     - Coloured strip for embedding vectors
     - ``pulse``, ``highlight_dim``, ``add_value_labels``
   * - ``TokenBox(text, token_id)``
     - Rounded rectangle for one token
     - ``highlight``, ``shake``, ``pop_in``, ``pop_out``
   * - ``LabeledBlock(label)``
     - Named rectangular block
     - ``highlight``, ``expand_to``
   * - ``SoftmaxCurve(logits)``
     - Probability bar chart
     - ``set_temperature``, ``show_values``
   * - ``MathLabel(latex)``
     - LaTeX equation label
     - ``write``, ``unwrite``
   * - ``ConnectionLine(srcs, tgts)``
     - Fully connected layer lines
     - ``draw``, ``activate``, ``pulse_all``

Animations (``llmanim.base.animations``)
----------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Description
   * - ``flow_through(mob, path)``
     - Animate an object along a path
   * - ``matrix_multiply_anim(A, B, C, scene)``
     - Step-by-step matrix multiplication
   * - ``highlight_sequence(boxes)``
     - Flash boxes one by one
   * - ``attention_flow(tokens, weights)``
     - Weighted attention arrows between tokens
   * - ``data_flow_arrow(A, B, label)``
     - Animated labelled arrow between mobjects
   * - ``equation_reveal(terms, scene)``
     - Build an equation term by term
   * - ``pulse_glow(mob)``
     - Expanding glow effect
   * - ``zoom_into(mob, scene)``
     - Zoom in and back out
   * - ``forward_pass_pulse(blocks)``
     - Light pulse travelling through layers

Utilities (``llmanim.base.utils``)
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Function
     - Description
   * - ``softmax(x, temperature)``
     - Numerically stable softmax
   * - ``scaled_dot_product(Q, K, V, mask)``
     - Full attention computation
   * - ``causal_mask(seq_len)``
     - Upper-triangular causal mask
   * - ``sinusoidal_pe(seq_len, d_model)``
     - Sinusoidal positional encoding
   * - ``make_attention_weights(seq_len, n_heads)``
     - Generate demo attention weights
   * - ``make_token_sequence(words)``
     - Create a demo token sequence
   * - ``value_to_color(v)``
     - Map a float to a Manim colour
   * - ``attention_palette(weights)``
     - Colour palette from attention weights
   * - ``apply_dark_theme(scene)``
     - Set a dark background on a Scene

Tokenization (``llmanim.tokenization.token_box``)
-------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Class
     - Description
   * - ``TokenRow(tokens, token_ids)``
     - A horizontal row of token boxes
   * - ``TokenBox(text, token_id)``
     - Individual token visualisation
   * - ``SpecialTokenBox(text)``
     - Special tokens such as ``[CLS]``, ``[SEP]``
   * - ``BPEStepDisplay``
     - Step-by-step byte-pair encoding merges
   * - ``VocabTable``
     - Vocabulary lookup table
   * - ``ContextWindowBar``
     - Context window capacity indicator

Colours (``llmanim.styles.colors``)
-----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Constant
     - Hex
     - Used for
   * - ``TOKEN_COLOR``
     - ``#4CAF50``
     - Tokens, raw input
   * - ``EMBEDDING_COLOR``
     - ``#2196F3``
     - Embeddings, weight matrices
   * - ``ATTENTION_COLOR``
     - ``#9C27B0``
     - Attention mechanisms
   * - ``FFN_COLOR``
     - ``#FF9800``
     - Feed-forward networks
   * - ``NORM_COLOR``
     - ``#00BCD4``
     - Layer normalization
   * - ``OUTPUT_COLOR``
     - ``#F44336``
     - Output logits
   * - ``HIGHLIGHT_COLOR``
     - ``#FFEB3B``
     - Highlights, focus
