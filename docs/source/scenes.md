# Scene reference

Every scene type a video spec can contain, with its fields. Generated from the installed library by `llmanim schema --markdown`; run `llmanim blocks NAME` for the version you have.

A video spec is a JSON/YAML object: `title`, `format` (landscape | vertical | square),
`background`, `pace`, and a list of `scenes`. Every scene has a `type` plus the fields below.
All scenes also accept: `heading`, `narration`, `hold`.

## Core scenes

### `title`

A title card with an optional subtitle.

| field | type | default | description |
|---|---|---|---|
| `text` | str | **required** | Main title. |
| `subtitle` | str | - | Smaller line below. |

```json
{
  "type": "title",
  "text": "How Attention Works",
  "subtitle": "A visual guide"
}
```

### `text`

One statement, shown large. Good for a key takeaway.

| field | type | default | description |
|---|---|---|---|
| `text` | str | **required** | The statement. |
| `size` | int | `40` | Font size. |
| `color` | str | `#FFFFFF` | Text colour (hex). |

```json
{
  "type": "text",
  "text": "Attention lets every token look at every other token."
}
```

### `bullets`

A list of points revealed one at a time.

| field | type | default | description |
|---|---|---|---|
| `items` | list[str] | **required** | The bullet points (2-7 works best). |

```json
{
  "type": "bullets",
  "heading": "Why it matters",
  "items": [
    "Captures long-range context",
    "Runs in parallel",
    "Scales with data"
  ]
}
```

### `equation`

A formula, or a sequence of formulas that morph into one another.

| field | type | default | description |
|---|---|---|---|
| `latex` | str | - | A LaTeX formula. |
| `steps` | list[str] | - | Several formulas shown in turn (use instead of latex). |
| `color` | str | `#FFFFFF` | Colour (hex). |

```json
{
  "type": "equation",
  "latex": "\\text{softmax}(x_i)=\\frac{e^{x_i}}{\\sum_j e^{x_j}}"
}
```

### `image`

Show an image file (a logo, a diagram, a screenshot, a chart exported elsewhere), scaled to fit.

| field | type | default | description |
|---|---|---|---|
| `path` | str | **required** | Path to a PNG or JPG, relative to the spec file. |
| `caption` | str | - | Optional caption under the image. |

```json
{
  "type": "image",
  "path": "logo.png"
}
```

## Llm scenes

### `tokens`

A row of token boxes, optionally highlighting some one after another.

| field | type | default | description |
|---|---|---|---|
| `tokens` | list[str] | **required** | The tokens to show. |
| `ids` | list[int] | - | Token ids (defaults to made-up ids). |
| `highlight` | list[int] | `[]` | Indices to highlight in sequence. |

```json
{
  "type": "tokens",
  "tokens": [
    "The",
    "cat",
    "sat",
    "down"
  ],
  "highlight": [
    1
  ]
}
```

### `attention`

An attention heatmap (rows = queries, columns = keys) that reveals row by row, then calls out what one token attends to. Use your own weights, auto-generated demo weights, or real ones from a Hugging Face model (model + text).

| field | type | default | description |
|---|---|---|---|
| `tokens` | list[str] | - | Tokens (optional if 'model' and 'text' are given). |
| `weights` | any | `auto` | 'auto' or a square matrix of attention weights. |
| `query` | int | - | Row to highlight (default: the last token). |
| `causal` | bool | `True` | For 'auto' weights: mask future tokens. |
| `seed` | int | `0` | Seed for 'auto' weights. |
| `model` | str | - | Hugging Face model id; needs `pip install llmanim[hf]`. |
| `text` | str | - | Text to run through 'model'. |
| `layer` | int | `-1` | Layer to read from 'model'. |
| `head` | any | `mean` | Head index, or 'mean' to average heads. |

```json
{
  "type": "attention",
  "heading": "Who does 'it' look at?",
  "tokens": [
    "the",
    "animal",
    "didn't",
    "cross",
    "it"
  ],
  "weights": [
    [
      1,
      0,
      0,
      0,
      0
    ],
    [
      0.3,
      0.7,
      0,
      0,
      0
    ],
    [
      0.1,
      0.5,
      0.4,
      0,
      0
    ],
    [
      0.1,
      0.3,
      0.2,
      0.4,
      0
    ],
    [
      0.05,
      0.8,
      0.05,
      0.02,
      0.08
    ]
  ],
  "query": 4
}
```

### `sampling`

How temperature, top-k and top-p reshape a next-token probability distribution.

| field | type | default | description |
|---|---|---|---|
| `tokens` | list[str] | **required** | Candidate next tokens (2-12). |
| `logits` | list[num] | **required** | One raw logit per token. |
| `temperature` | list[num] | `[1.0]` | Temperatures to step through, e.g. [1.0, 0.5, 2.0]. |
| `top_k` | int | - | Then keep only the k most likely tokens. |
| `top_p` | num | - | Then keep the smallest set with cumulative probability >= p. |

```json
{
  "type": "sampling",
  "heading": "Temperature changes the odds",
  "tokens": [
    "Paris",
    "London",
    "Rome",
    "pizza",
    "cat"
  ],
  "logits": [
    4.0,
    2.6,
    2.3,
    0.4,
    -1.0
  ],
  "temperature": [
    1.0,
    0.4,
    2.0
  ],
  "top_k": 3
}
```

### `pipeline`

A left-to-right flow of steps with arrows, an optional feedback loop, and a pulse that travels through it. Use it for RAG, RLHF, agent loops, training pipelines, anything with stages.

| field | type | default | description |
|---|---|---|---|
| `steps` | list[str] | **required** | Step names (2-7). |
| `details` | list[str] | - | A short line of detail under each step. |
| `loop` | bool | `False` | Draw an arrow from the last step back to the first. |
| `loop_label` | str | - | Label for the loop arrow, e.g. 'repeat'. |

```json
{
  "type": "pipeline",
  "heading": "Retrieval-augmented generation",
  "steps": [
    "Question",
    "Embed",
    "Vector search",
    "Top-k chunks",
    "LLM",
    "Answer"
  ],
  "details": [
    "user query",
    "to a vector",
    "nearest neighbours",
    "added to prompt",
    "reads context",
    "grounded reply"
  ]
}
```

### `lora`

LoRA fine-tuning: instead of updating a huge weight matrix W, learn two thin matrices B and A whose product is the update. Shows the matrices to scale and the parameter saving.

| field | type | default | description |
|---|---|---|---|
| `d_in` | int | `4096` | Input width of the weight matrix. |
| `d_out` | int | `4096` | Output width of the weight matrix. |
| `rank` | int | `8` | LoRA rank r. |

```json
{
  "type": "lora",
  "heading": "LoRA: train 0.4% of the weights",
  "d_in": 4096,
  "d_out": 4096,
  "rank": 8
}
```

### `quantization`

Quantization: real-valued weights snap to a small grid of levels. Shows the rounding error for each bit width, then the memory a model needs at each precision.

| field | type | default | description |
|---|---|---|---|
| `bits` | list[int] | `[8, 4, 3]` | Bit widths to step through (2-8). |
| `params_billion` | num | `7` | Model size in billions of parameters, for the memory bars. |
| `seed` | int | `1` | Seed for the sample weights. |

```json
{
  "type": "quantization",
  "heading": "Quantization",
  "bits": [
    8,
    4,
    3
  ],
  "params_billion": 7
}
```

### `scaling_law`

Scaling laws: test loss falls as a straight line on log-log axes as compute (or data, or parameters) grows. Use your own measurements, or generate a clean synthetic curve.

| field | type | default | description |
|---|---|---|---|
| `points` | any | - | Optional list of [x, y] measurements (both positive). |
| `exponent` | num | `0.05` | For generated data: loss ~ x^-exponent. |
| `x_label` | str | `compute (FLOPs)` | X axis label. |
| `y_label` | str | `test loss` | Y axis label. |
| `x_range` | list[num] | `[1e+18, 1e+24]` | For generated data: smallest and largest x. |
| `seed` | int | `2` | Noise seed for generated data. |

```json
{
  "type": "scaling_law",
  "heading": "Scaling laws",
  "exponent": 0.05
}
```

### `gradient_descent`

Gradient descent on a loss curve: the same start with different learning rates, so you can see too small (slow), about right, and too large (diverges).

| field | type | default | description |
|---|---|---|---|
| `learning_rates` | list[num] | `[0.05, 0.4, 1.05]` | Learning rates to try, one after another (1-4). |
| `steps` | int | `10` | Update steps per run. |
| `start` | num | `2.5` | Starting x position. |
| `function` | str | `bowl` | Shape of the loss curve. One of: bowl, bumpy. |

```json
{
  "type": "gradient_descent",
  "heading": "The learning rate matters"
}
```

### `bpe_train`

Byte-pair encoding, learned for real: starting from single characters, repeatedly merge the most frequent adjacent pair. Runs the actual algorithm on the word counts you give it.

| field | type | default | description |
|---|---|---|---|
| `words` | dict | `{'low': 5, 'lower': 2, 'newest': 6, 'widest': 3}` | Word counts, e.g. {low: 5, lower: 2} (2-6 words). |
| `merges` | int | `5` | How many merges to learn. |

```json
{
  "type": "bpe_train",
  "heading": "Learning a vocabulary with BPE"
}
```

## Data scenes

### `bar_chart`

Bars for a set of values. Give several 'frames' of values to animate changes over time (a bar race when 'sort' is on).

| field | type | default | description |
|---|---|---|---|
| `labels` | list[str] | **required** | One label per bar. |
| `values` | any | **required** | A list of numbers, or a list of such lists (one per frame). |
| `frames` | list[str] | - | A caption per frame (e.g. years) when values has frames. |
| `orientation` | str | `horizontal` | Bar direction. One of: horizontal, vertical. |
| `sort` | bool | `False` | Order bars by value in every frame. |
| `value_format` | str | `{:,.0f}` | Python format for value labels, e.g. '{:.1f}%'. |

```json
{
  "type": "bar_chart",
  "heading": "Parameters (billions)",
  "labels": [
    "GPT-2",
    "GPT-3",
    "Llama 2",
    "Llama 3"
  ],
  "values": [
    1.5,
    175,
    70,
    405
  ],
  "sort": true,
  "value_format": "{:,.1f}"
}
```

### `line_chart`

One or more lines over a shared x axis, drawn in sequence with a legend.

| field | type | default | description |
|---|---|---|---|
| `x` | list[num] | **required** | Shared x values. |
| `series` | dict | **required** | Mapping of series name to its list of y values. |
| `x_label` | str | - | X axis label. |
| `y_label` | str | - | Y axis label. |

```json
{
  "type": "line_chart",
  "heading": "Training loss",
  "x": [
    0,
    100,
    200,
    300,
    400
  ],
  "series": {
    "train": [
      4.2,
      2.8,
      2.1,
      1.8,
      1.7
    ],
    "val": [
      4.3,
      3.0,
      2.4,
      2.2,
      2.2
    ]
  },
  "x_label": "step",
  "y_label": "loss"
}
```

## Stats scenes

### `distribution`

A probability distribution. Optionally sweep one parameter to see how the shape changes, and shade a region to show its probability.

| field | type | default | description |
|---|---|---|---|
| `kind` | str | **required** | Which distribution. One of: normal, t, chi2, exponential, uniform, beta, gamma, binomial, poisson. |
| `params` | dict | `{}` | Parameters, e.g. {mu: 0, sigma: 1}. Defaults: normal(mu, sigma); t(df); chi2(df); exponential(rate); uniform(a, b); beta(a, b); gamma(k, theta); binomial(n, p); poisson(mu) |
| `sweep` | dict | - | {param: 'sigma', values: [0.5, 1, 2]} - animate one parameter. |
| `shade` | dict | - | {lo: -1, hi: 1} - shade P(lo <= X <= hi) (omit lo or hi for a tail). |

```json
{
  "type": "distribution",
  "heading": "The normal distribution",
  "kind": "normal",
  "params": {
    "mu": 0,
    "sigma": 1
  },
  "shade": {
    "lo": -1,
    "hi": 1
  }
}
```

### `clt`

Central limit theorem: histograms of sample means from any source distribution converge to a bell curve as the sample size n grows.

| field | type | default | description |
|---|---|---|---|
| `source` | str | `exponential` | Distribution samples are drawn from. One of: normal, t, chi2, exponential, uniform, beta, gamma, binomial, poisson. |
| `params` | dict | `{}` | Parameters of the source distribution. |
| `n` | list[int] | `[1, 2, 5, 30]` | Sample sizes to step through. |
| `samples` | int | `3000` | How many sample means per histogram. |
| `bins` | int | `32` | Histogram bins. |
| `seed` | int | `0` | Random seed. |

```json
{
  "type": "clt",
  "heading": "Averages become bell-shaped",
  "source": "exponential",
  "params": {
    "rate": 1
  },
  "n": [
    1,
    3,
    10,
    40
  ]
}
```

### `histogram`

How binning changes the story: the same data with more and more bins. Data can be inline, a CSV column, or generated from a distribution.

| field | type | default | description |
|---|---|---|---|
| `data` | list[num] | - | The values. |
| `csv` | str | - | Path to a CSV file (relative to the spec). |
| `column` | any | - | CSV column name or index (default: first column). |
| `generate` | dict | - | {kind: 'normal', params: {...}, n: 500, seed: 0}. |
| `bins` | list[int] | `[3, 8, 20, 50]` | Bin counts to step through. |

```json
{
  "type": "histogram",
  "heading": "Choosing the bin count",
  "generate": {
    "kind": "normal",
    "params": {
      "mu": 50,
      "sigma": 10
    },
    "n": 400
  }
}
```

### `regression`

A scatter plot where the best-fit line is found by least squares, with residuals drawn and R² reported.

| field | type | default | description |
|---|---|---|---|
| `x` | list[num] | - | x values. |
| `y` | list[num] | - | y values. |
| `generate` | dict | - | {n: 40, slope: 2, intercept: 1, noise: 2, seed: 0}. |
| `residuals` | bool | `True` | Draw the residual segments. |
| `x_label` | str | - | X axis label. |
| `y_label` | str | - | Y axis label. |

```json
{
  "type": "regression",
  "heading": "Least-squares fit",
  "generate": {
    "n": 30,
    "slope": 1.5,
    "intercept": 2,
    "noise": 2
  }
}
```

### `hypothesis_test`

A hypothesis test on a z or t statistic: the null distribution, the rejection region, the observed statistic, and the p-value.

| field | type | default | description |
|---|---|---|---|
| `statistic` | num | **required** | The observed test statistic. |
| `test` | str | `z` | Reference distribution. One of: z, t. |
| `df` | num | `10` | Degrees of freedom (t test only). |
| `alpha` | num | `0.05` | Significance level. |
| `tail` | str | `two` | Alternative hypothesis. One of: two, left, right. |

```json
{
  "type": "hypothesis_test",
  "heading": "Is the result significant?",
  "statistic": 2.3,
  "test": "z",
  "alpha": 0.05,
  "tail": "two"
}
```

### `confidence_interval`

What '95% confident' really means: draw many samples, build an interval from each, and watch how often the true mean is captured.

| field | type | default | description |
|---|---|---|---|
| `mu` | num | `0` | True population mean. |
| `sd` | num | `1` | Population standard deviation. |
| `n` | int | `25` | Sample size. |
| `level` | num | `0.95` | Confidence level. |
| `repeats` | int | `30` | How many intervals to draw. |
| `seed` | int | `3` | Random seed. |

```json
{
  "type": "confidence_interval",
  "heading": "Confidence intervals",
  "mu": 50,
  "sd": 10,
  "n": 25,
  "level": 0.9,
  "repeats": 30
}
```

### `bayes_update`

Bayesian updating of a coin's heads-probability: a Beta prior sharpens into a posterior as flips arrive.

| field | type | default | description |
|---|---|---|---|
| `prior` | dict | `{'a': 1, 'b': 1}` | Beta prior {a, b}. |
| `observations` | list[int] | - | Flips: 1 = heads, 0 = tails. |
| `generate` | dict | - | {n: 20, p: 0.7, seed: 1} - simulate flips of a biased coin. |

```json
{
  "type": "bayes_update",
  "heading": "Learning a coin's bias",
  "generate": {
    "n": 20,
    "p": 0.7,
    "seed": 2
  }
}
```

## Architecture scenes

### `ffn`

The feed-forward network inside every transformer block: the vector expands from d_model to d_ff, passes through an activation, then compresses back.

| field | type | default | description |
|---|---|---|---|
| `d_model` | int | `512` | Model width. |
| `d_ff` | int | `2048` | Hidden width (often 4x d_model). |
| `activation` | str | `gelu` | Activation function. One of: relu, gelu, silu. |

```json
{
  "type": "ffn",
  "heading": "Feed-forward network",
  "d_model": 512,
  "d_ff": 2048,
  "activation": "gelu"
}
```

### `activation_functions`

Activation curves (ReLU, GELU, SiLU ...) drawn together, then each highlighted in turn.

| field | type | default | description |
|---|---|---|---|
| `functions` | list[str] | `['relu', 'gelu', 'silu']` | Which curves to draw. |

```json
{
  "type": "activation_functions",
  "heading": "Activation functions",
  "functions": [
    "relu",
    "gelu",
    "silu"
  ]
}
```

### `moe_router`

Mixture-of-Experts routing: a router scores every expert and sends the token to only the top-k.

| field | type | default | description |
|---|---|---|---|
| `n_experts` | int | `8` | Number of experts. |
| `top_k` | int | `2` | Experts used per token. |

```json
{
  "type": "moe_router",
  "heading": "Mixture of experts",
  "n_experts": 8,
  "top_k": 2
}
```

### `transformer_block`

One transformer block: attention and feed-forward sublayers with layer norms and residual connections, then data flowing through it.

| field | type | default | description |
|---|---|---|---|
| `style` | str | `gpt` | Architecture family. One of: gpt, encoder, decoder, llama. |

```json
{
  "type": "transformer_block",
  "heading": "Inside a transformer block",
  "style": "gpt"
}
```

### `layer_stack`

N identical blocks stacked: how depth builds up a model.

| field | type | default | description |
|---|---|---|---|
| `n_layers` | int | `4` | Layers to draw. |
| `style` | str | `gpt` | Architecture family. One of: gpt, encoder, decoder, llama. |

```json
{
  "type": "layer_stack",
  "heading": "Stacking layers",
  "n_layers": 6
}
```

### `layer_norm`

LayerNorm step by step: subtract the mean, divide by the spread, then scale and shift.

| field | type | default | description |
|---|---|---|---|
| `values` | list[num] | `[0.5, -1.2, 2.0, 0.1, -0.4, 1.3]` | The activation vector (3-10 numbers). |
| `compact` | bool | `False` | Show a single box instead of every step. |

```json
{
  "type": "layer_norm",
  "heading": "Layer normalisation",
  "values": [
    0.5,
    -1.2,
    2.0,
    0.1,
    -0.4,
    1.3
  ]
}
```

### `rms_norm`

RMSNorm, the cheaper normalisation used in LLaMA, Mistral and most modern LLMs.

| field | type | default | description |
|---|---|---|---|
| `values` | list[num] | `[0.5, -1.2, 2.0, 0.1, -0.4, 1.3]` | The activation vector (3-10 numbers). |
| `compact` | bool | `False` | Show a single box instead of every step. |

```json
{
  "type": "rms_norm",
  "heading": "RMSNorm",
  "values": [
    0.5,
    -1.2,
    2.0,
    0.1,
    -0.4,
    1.3
  ]
}
```

### `residual_connection`

A residual (skip) connection around a sublayer: x + Sublayer(x).

| field | type | default | description |
|---|---|---|---|
| `sublayer` | str | `Attention` | Name of the sublayer. |
| `show_formula` | bool | `True` | Show the formula. |

```json
{
  "type": "residual_connection",
  "heading": "Residual connections",
  "sublayer": "Attention"
}
```

### `prenorm_vs_postnorm`

Pre-norm versus post-norm placement of LayerNorm, side by side.

| field | type | default | description |
|---|---|---|---|
| `sublayer` | str | `Attention` | Name of the sublayer. |

```json
{
  "type": "prenorm_vs_postnorm",
  "heading": "Where does the norm go?"
}
```

### `qkv_projection`

The three learned projections that turn each token vector into Query, Key and Value.

| field | type | default | description |
|---|---|---|---|
| `d_model` | int | `6` | Input width (small numbers draw best). |
| `d_k` | int | `4` | Projected width. |
| `orientation` | str | `horizontal` | Layout. One of: horizontal, vertical. |

```json
{
  "type": "qkv_projection",
  "heading": "Query, Key, Value"
}
```

### `multi_head_grid`

Several attention heads running in parallel, each with its own pattern.

| field | type | default | description |
|---|---|---|---|
| `num_heads` | int | `4` | Number of heads. |
| `tokens` | list[str] | `['the', 'cat', 'sat', 'down']` | Tokens (2-6). |

```json
{
  "type": "multi_head_grid",
  "heading": "Multi-head attention"
}
```

### `model_overview`

The whole model as one stack: embeddings, N blocks, output head, with data flowing through.

| field | type | default | description |
|---|---|---|---|
| `n_layers` | int | `12` | Layers. |
| `style` | str | `gpt` | Architecture family. One of: gpt, encoder, decoder, encoder_decoder, bert, llama. |
| `show_params` | bool | `True` | Show parameter counts. |

```json
{
  "type": "model_overview",
  "heading": "A GPT-style model",
  "n_layers": 12
}
```

### `architecture_families`

Encoder-only vs decoder-only vs encoder-decoder models, side by side.

| field | type | default | description |
|---|---|---|---|
| `highlight` | str | `Decoder` | Part of a family name to spotlight at the end. |

```json
{
  "type": "architecture_families",
  "heading": "Three families",
  "highlight": "Decoder"
}
```

### `model_comparison`

A table comparing well-known models (size, context, family).

| field | type | default | description |
|---|---|---|---|

```json
{
  "type": "model_comparison",
  "heading": "Model zoo"
}
```

## Embeddings scenes

### `embedding_lookup`

How a token id becomes a vector: a row lookup in the embedding matrix.

| field | type | default | description |
|---|---|---|---|
| `token` | str | `king` | The token text. |
| `token_id` | int | `4` | Its id. |
| `vocab_size` | int | `32` | Rows to draw. |
| `d_model` | int | `8` | Vector width. |

```json
{
  "type": "embedding_lookup",
  "heading": "Token to vector"
}
```

### `embedding_space`

Words as points in space, with arrows showing analogies like king - man + woman = queen.

| field | type | default | description |
|---|---|---|---|
| `points` | dict | - | Optional {token: [x, y]} (x, y between -4 and 4). Default: king, queen, man, woman, prince, princess. |
| `analogies` | any | `[['man', 'woman'], ['king', 'queen']]` | List of [from, to] token pairs to draw arrows between. |

```json
{
  "type": "embedding_space",
  "heading": "Meaning has geometry"
}
```

### `rope`

Rotary position embeddings: positions become rotations of a 2-D slice of the vector.

| field | type | default | description |
|---|---|---|---|
| `d_model` | int | `64` | Model width. |
| `dim_pair` | int | `0` | Which pair of dimensions to draw (0 rotates fastest). |

```json
{
  "type": "rope",
  "heading": "Rotary position embeddings"
}
```

### `positional_waves`

Sinusoidal positional encoding as stacked sine waves of different frequencies.

| field | type | default | description |
|---|---|---|---|
| `d_model` | int | `8` | Width. |
| `n_waves` | int | `3` | Waves to draw. |
| `seq_len` | int | `10` | Positions. |

```json
{
  "type": "positional_waves",
  "heading": "Sinusoidal positions"
}
```

### `positional_matrix`

The full positional-encoding matrix as a heatmap (rows = positions).

| field | type | default | description |
|---|---|---|---|
| `seq_len` | int | `12` | Positions. |
| `d_model` | int | `16` | Width. |

```json
{
  "type": "positional_matrix",
  "heading": "Position matrix"
}
```

### `bpe_merge`

One byte-pair-encoding merge step: the most frequent adjacent pair becomes a new token.

| field | type | default | description |
|---|---|---|---|
| `tokens` | list[str] | `['l', 'o', 'w', 'e', 'r']` | Current symbols. |
| `pair` | list[str] | `['l', 'o']` | The adjacent pair to merge. |
| `pair_freq` | int | `8` | How often the pair occurs in the corpus. |
| `step` | int | `1` | Merge number. |

```json
{
  "type": "bpe_merge",
  "heading": "Byte-pair encoding"
}
```

## Inference scenes

### `kv_cache`

The KV cache growing one slot per generated token, and why it makes generation fast.

| field | type | default | description |
|---|---|---|---|
| `tokens` | list[str] | `['The', 'cat', 'sat', 'on', 'the']` | Tokens generated one by one (2-10). |
| `max_seq_len` | int | - | Cache slots (default: number of tokens + 2). |
| `show_speed_bar` | bool | `True` | Finish with the speed comparison. |

```json
{
  "type": "kv_cache",
  "heading": "The KV cache"
}
```

### `inference_loop`

Autoregressive generation: feed the prompt, then append one predicted token at a time.

| field | type | default | description |
|---|---|---|---|
| `prompt` | list[str] | `['The', 'cat']` | Prompt tokens (1-5). |
| `generated` | list[str] | `['sat', 'on', 'the']` | Tokens the model then generates (1-6). |
| `show_kv_cache` | bool | `True` | Show the cache alongside. |

```json
{
  "type": "inference_loop",
  "heading": "Generating text"
}
```

### `context_window`

A context window filling up with tokens, optionally overflowing.

| field | type | default | description |
|---|---|---|---|
| `max_tokens` | int | `16` | Window size in slots. |
| `fill` | int | `12` | How many slots to fill. |
| `overflow` | bool | `False` | Finish with an overflow warning. |

```json
{
  "type": "context_window",
  "heading": "The context window"
}
```

### `speculative_decoding`

Speculative decoding: a small draft model guesses several tokens, and the big model checks them all in ONE pass, keeping the correct prefix. Faster generation with identical output.

| field | type | default | description |
|---|---|---|---|
| `context` | str | `The capital of France is` | Text generated so far. |
| `draft` | list[str] | `['Paris', ',', 'a', 'city', 'of']` | Tokens proposed by the draft model (2-6). |
| `accepted` | int | `2` | How many draft tokens the big model accepts. |
| `correction` | str | `which` | The token the big model supplies at the first rejection. |

```json
{
  "type": "speculative_decoding",
  "heading": "Speculative decoding"
}
```

### `flash_attention`

FlashAttention: the N x N attention matrix is computed tile by tile in fast on-chip memory with a running softmax, so it is never written out in full. Same result, far less memory traffic.

| field | type | default | description |
|---|---|---|---|
| `tiles` | int | `4` | Tiles per side of the matrix (2-8). |
| `context` | int | `4096` | Sequence length N, for the memory figures. |

```json
{
  "type": "flash_attention",
  "heading": "FlashAttention"
}
```

## Code scenes

### `code`

A syntax-highlighted code listing that appears line by line, then spotlights ranges of lines with a note under each. Any language Pygments knows (python, javascript, bash, c, rust ...).

| field | type | default | description |
|---|---|---|---|
| `code` | str | **required** | The source code (up to 28 lines of up to 100 characters). |
| `language` | str | `python` | Language for highlighting. |
| `highlight` | any | - | Lines to spotlight one after another: a line number, [first, last], or {lines: [first, last], note: 'text'}. Line numbers start at 1. |
| `line_numbers` | bool | `True` | Show line numbers. |
| `filename` | str | - | Optional title shown above the code, e.g. attention.py. |

```json
{
  "type": "code",
  "heading": "Scaled dot-product attention",
  "language": "python",
  "filename": "attention.py",
  "code": "def attention(q, k, v):\n    d = q.shape[-1]\n    scores = q @ k.T / d ** 0.5\n    weights = softmax(scores, dim=-1)\n    return weights @ v",
  "highlight": [
    {
      "lines": [
        3,
        3
      ],
      "note": "compare every query with every key"
    },
    {
      "lines": [
        4,
        4
      ],
      "note": "turn scores into weights that sum to 1"
    },
    {
      "lines": [
        5,
        5
      ],
      "note": "mix the values using those weights"
    }
  ]
}
```

## Interpretability scenes

### `logit_lens`

The logit lens: decode every layer's residual stream as if it were the output, and watch the right answer emerge as depth increases. Use your own numbers, an illustrative curve, or a real model (model + text).

| field | type | default | description |
|---|---|---|---|
| `prompt` | str | `The Eiffel Tower is in the city of` | The text the model is completing. |
| `candidates` | list[str] | `['Paris', 'London', 'Rome', 'Berlin', 'the']` | Tokens to track (2-8). |
| `probs` | any | - | Matrix [layers x candidates] of probabilities. Omit for an illustrative curve. |
| `layers` | int | `12` | Layers, for the illustrative curve. |
| `answer` | str | - | The correct candidate (default: the first). |
| `seed` | int | `3` | Seed for the illustrative curve. |
| `model` | str | - | Hugging Face causal LM id; needs `pip install llmanim[hf]`. |
| `text` | str | - | Text to run through 'model' (defaults to 'prompt'). |

```json
{
  "type": "logit_lens",
  "heading": "The logit lens"
}
```

### `induction_heads`

Induction heads, the circuit behind in-context copying: when the text repeats '[A][B] ... [A]', a previous-token head and an induction head team up to predict '[B]'.

| field | type | default | description |
|---|---|---|---|
| `tokens` | list[str] | `['Harry', 'Potter', 'was', 'odd', '.', 'Then', 'Harry']` | A token sequence whose LAST token also appeared earlier (with a token after it), 4-14 tokens. |

```json
{
  "type": "induction_heads",
  "heading": "How models copy from context"
}
```

### `attention_patterns`

Different attention heads learn different jobs. Shows several head patterns side by side (previous-token, attention sink, local window, induction ...) and explains each.

| field | type | default | description |
|---|---|---|---|
| `tokens` | list[str] | `['The', 'cat', 'sat', '.', 'The', 'cat', 'sat', '.']` | Tokens the patterns are drawn over (4-12). Repeat a phrase to see the induction stripe. |
| `patterns` | list[str] | `['previous_token', 'first_token', 'local_window', 'induction']` | Which head types to draw (2-6). |

```json
{
  "type": "attention_patterns",
  "heading": "Attention heads specialise"
}
```

## Training scenes

### `lr_schedule`

Learning-rate schedules over training: linear warmup, then cosine / linear / step decay (or constant). Draw one or compare several.

| field | type | default | description |
|---|---|---|---|
| `schedules` | list[str] | `['warmup_cosine']` | Which schedules to draw (1-4). |
| `peak_lr` | num | `0.0003` | Peak learning rate. |
| `steps` | int | `10000` | Total training steps. |
| `warmup_steps` | int | `1000` | Warmup length. |
| `min_lr_ratio` | num | `0.1` | Final lr as a fraction of the peak. |

```json
{
  "type": "lr_schedule",
  "heading": "Warmup, then decay",
  "schedules": [
    "warmup_cosine",
    "warmup_linear"
  ]
}
```

### `optimizer_race`

SGD, momentum and Adam racing down a steep ravine (a stretched bowl). SGD zig-zags, momentum builds speed along the valley, Adam adapts each direction. Each uses a well-tuned setting.

| field | type | default | description |
|---|---|---|---|
| `optimizers` | list[str] | `['sgd', 'momentum', 'adam']` | Which optimizers to race (1-3). |
| `ravine` | num | `30` | How stretched the bowl is (condition number). |
| `steps` | int | `40` | Update steps. |

```json
{
  "type": "optimizer_race",
  "heading": "Optimizers on a ravine"
}
```

## Alignment scenes

### `preference_pairs`

Learning from human preferences: for one prompt, annotators prefer one answer over another. RLHF trains a reward model on such pairs; DPO skips the reward model and optimises the preference directly.

| field | type | default | description |
|---|---|---|---|
| `prompt` | str | `Explain gravity to a child.` | The prompt both answers respond to. |
| `chosen` | str | `Gravity is the invisible pull that keeps us on the ground.` | The answer annotators preferred. |
| `rejected` | str | `Gravity is described by general relativity as spacetime curvature.` | The answer they rejected. |
| `reward_chosen` | num | `2.1` | Reward-model score of the chosen answer. |
| `reward_rejected` | num | `-0.8` | Reward-model score of the rejected answer. |
| `method` | str | `rlhf` | Which training recipe to describe. One of: rlhf, dpo. |

```json
{
  "type": "preference_pairs",
  "heading": "Learning from preferences"
}
```

