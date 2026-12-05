Directory Structure
===================

.. code-block:: text

   LLManim/
   ├── llmanim/                                  # the installed package (import llmanim)
   │   ├── attention/                            # Q/K/V projection, scores, output, multi-head
   │   │   ├── attention_output.py               # weighted sum, output vector, single-head summary
   │   │   ├── attention_score.py                # dot product, scaling, causal mask, softmax, heatmap
   │   │   ├── multi_head.py                     # head split, grid, concat, output projection
   │   │   └── qkv_projection.py                 # input and weight matrices, Q K V display, linear layer
   │   ├── base/                                 # building blocks shared by every component
   │   │   ├── animations.py                     # standalone animation functions for self.play()
   │   │   ├── shapes.py                         # MatrixBox, VectorBar, TokenBox, SoftmaxCurve, ConnectionLine ...
   │   │   ├── tex.py                            # no-LaTeX math renderer (Pango/Unicode)
   │   │   └── utils.py                          # math, layout, colour, timing and demo-data helpers
   │   ├── blocks/                               # full transformer block
   │   │   └── transformer_block.py              # encoder, decoder and GPT block diagrams, layer stack
   │   ├── embeddings/                           # embedding lookup and positional encoding
   │   │   ├── embedding_lookup.py               # embedding matrix, token to vector, vector space
   │   │   └── positional_encoding.py            # sine waves, PE matrix, RoPE rotation
   │   ├── examples/                             # demo scripts shipped inside the wheel
   │   ├── feedforward/                          # feed-forward network
   │   │   └── ffn.py                            # FFN block, activation curves, neuron firing, MoE router
   │   ├── normalization/                        # layer normalization
   │   │   └── layer_norm.py                     # LayerNorm, RMSNorm, residual, pre vs post norm
   │   ├── output/                               # logits and sampling
   │   │   └── logits_sampling.py                # logits bars, temperature, top-k, top-p, KV cache
   │   ├── spec/                                 # declarative videos: describe a video in YAML/JSON, render it
   │   │   ├── blocks_assets.py                  # architecture, embedding and inference scenes
   │   │   ├── blocks_code.py                    # syntax-highlighted code scene
   │   │   ├── blocks_core.py                    # text, equations, tokens, attention, charts, sampling
   │   │   ├── blocks_interp.py                  # logit lens, induction heads, head patterns
   │   │   ├── blocks_llm.py                     # scenes beyond the component library
   │   │   ├── blocks_more.py                    # training, efficiency, alignment, BPE, images
   │   │   ├── blocks_stats.py                   # statistics scenes
   │   │   ├── io.py                             # load_spec, validate_spec, SpecError
   │   │   ├── registry.py                       # block registry: typed params, validation
   │   │   ├── runtime.py                        # render(), SpecScene, subtitles and chapters
   │   │   ├── schema.py                         # JSON Schema and Markdown reference from the registry
   │   │   └── ui.py                             # small drawing helpers shared by blocks
   │   ├── specs/                                # starter YAML specs used by llmanim init
   │   │   ├── attention.yaml                    
   │   │   ├── interp.yaml                       
   │   │   ├── llm_tour.yaml                     
   │   │   └── stats.yaml                        
   │   ├── stats/                                # numerics for the statistics scenes (NumPy/SciPy)
   │   │   └── dist.py                           # distribution registry, pdf/pmf, support, sampling
   │   ├── styles/                               # colours, constants, fonts
   │   │   ├── colors.py                         # TOKEN_COLOR, ATTENTION_COLOR, ...
   │   │   ├── constants.py                      # scene-wide constants: SCENE, TIMING, LAYOUT, MATRIX, TOKEN ...
   │   │   └── fonts.py                          # FONTS registry and STYLE bundles
   │   ├── tokenization/                         # tokens and vocabularies
   │   │   └── token_box.py                      # TokenRow, TokenBox, BPE steps, vocab table, context window
   │   ├── __init__.py                           # public API, __version__, set_latex_mode
   │   ├── __main__.py                           # python -m llmanim entry point
   │   ├── cli.py                                # the llmanim command
   │   ├── full_model.py                         # whole-model scenes
   │   └── hf.py                                 # optional Hugging Face bridge: real attention and logit lens
   ├── examples/                                 # five standalone video scripts (not installed)
   │   ├── 01_what_is_a_token.py                 
   │   ├── 02_token_embeddings.py                
   │   ├── 03_attention_mechanism.py             
   │   ├── 04_multi_head_attention.py            
   │   ├── 05_full_forward_pass.py               
   │   └── sample.py                             
   ├── videos/                                   # rendered GIFs of every example scene
   ├── notebooks/                                # quick-start notebook
   │   └── LLManim_quickstart.ipynb              
   ├── skills/                                   # llmanim-video skill: lets an AI assistant write videos as YAML
   │   └── llmanim-video/                        
   ├── tests/                                    # pytest suite
   ├── docs/                                     # this documentation (Sphinx + Furo)
   │   ├── source/                               # pages, API reference, static assets
   │   └── requirements.txt                      
   ├── Dockerfile                                # container image with Manim, FFmpeg and Pango (LaTeX optional via build arg)
   ├── pyproject.toml                            # packaging and dependencies
   ├── README.md                                 # overview and quick start
   ├── CHANGELOG.md                              # release notes
   ├── CONTRIBUTING.md                           # how to contribute
   └── LICENSE                                   # MIT

``llmanim/`` is the installed package. ``examples/`` and ``videos/`` are not installed with ``pip``;
clone the repository to use them. The ``llmanim/spec`` package powers the ``llmanim render`` command.
