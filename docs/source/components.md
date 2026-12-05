# Components

The building blocks you import when you write Manim scenes yourself. The full class and function reference, generated from the docstrings, is under *Reference* on the home page.

## Base Shapes — `llmanim.base.shapes`

| Class | Description | Key Methods |
|-------|-------------|-------------|
| `MatrixBox(rows, cols)` | Colored grid for weight matrices | `.highlight_row(r)`, `.highlight_col(c)`, `.fill_anim()` |
| `VectorBar(dim, values)` | Colored strip for embedding vectors | `.pulse()`, `.highlight_dim(i)`, `.add_value_labels()` |
| `TokenBox(text, token_id)` | Rounded rectangle for a single token | `.highlight()`, `.shake()` (see note under Tokenization) |
| `LabeledBlock(label)` | Named rectangular block | `.highlight()`, `.expand_to(mob)` |
| `SoftmaxCurve(logits)` | Probability bar chart | `.set_temperature(T)`, `.show_values()` |
| `MathLabel(latex)` | LaTeX equation label | `.write()`, `.unwrite()` |
| `ConnectionLine(srcs, tgts)` | Fully connected layer lines | `.draw()`, `.activate(i,j)`, `.pulse_all()` |

## Animations — `llmanim.base.animations`

| Function | Description |
|----------|-------------|
| `flow_through(mob, path)` | Animate an object along a path |
| `matrix_multiply_anim(A, B, C, scene)` | Step-by-step matrix multiplication |
| `highlight_sequence(boxes)` | Flash boxes one by one |
| `attention_flow(tokens, weights)` | Weighted attention arrows between tokens |
| `data_flow_arrow(A, B, label)` | Animated labeled arrow between mobjects |
| `equation_reveal(terms, scene)` | Build an equation term by term |
| `pulse_glow(mob)` | Expanding glow effect |
| `zoom_into(mob, scene)` | Zoom in and back out |
| `forward_pass_pulse(blocks)` | Light pulse travelling through layers |

## Utilities — `llmanim.base.utils`

| Function | Description |
|----------|-------------|
| `softmax(x, temperature)` | Numerically stable softmax |
| `scaled_dot_product(Q, K, V, mask)` | Full attention computation |
| `causal_mask(seq_len)` | Upper-triangular causal mask |
| `sinusoidal_pe(seq_len, d_model)` | Sinusoidal positional encoding |
| `make_attention_weights(seq_len, n_heads)` | Generate demo attention weights |
| `make_token_sequence(words)` | Create a demo token sequence |
| `value_to_color(v)` | Map a float to a Manim color |
| `attention_palette(weights)` | Color palette from attention weights |
| `apply_dark_theme(scene)` | Set dark background on a Scene |

## Tokenization — `llmanim.tokenization.token_box`

| Class | Description |
|-------|-------------|
| `TokenRow(tokens, token_ids)` | A horizontal row of token boxes |
| `TokenBox(text, token_id)` | Individual token visualization |
| `SpecialTokenBox(text)` | Special tokens like `[CLS]`, `[SEP]` |
| `BPEStepDisplay` | Step-by-step byte-pair-encoding merges |
| `VocabTable` | Vocabulary lookup table |
| `ContextWindowBar` | Context window capacity indicator |
| `TokenSplitAnimation` | A word splitting into sub-word tokens |
| `TokenIDMapping` | Token to integer-ID lookup |

> **Note:** there are two `TokenBox` classes. `llmanim.tokenization.token_box.TokenBox` adds
> `.pop_in()` / `.pop_out()`; `llmanim.base.shapes.TokenBox` is the lighter variant.
