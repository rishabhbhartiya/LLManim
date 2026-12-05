"""Declarative video specs: describe a video as JSON/YAML, render it with Manim."""

from llmanim.spec.io import SpecError, load_spec, validate_spec  # noqa: F401
from llmanim.spec.runtime import RenderResult, render  # noqa: F401
from llmanim.spec.schema import json_schema, markdown_reference  # noqa: F401

# importing the block modules registers them
from llmanim.spec import blocks_core as _blocks_core  # noqa: F401,E402
from llmanim.spec import blocks_stats as _blocks_stats  # noqa: F401,E402
from llmanim.spec import blocks_assets as _blocks_assets  # noqa: F401,E402
from llmanim.spec import blocks_llm as _blocks_llm  # noqa: F401,E402
from llmanim.spec import blocks_code as _blocks_code  # noqa: F401,E402
from llmanim.spec import blocks_interp as _blocks_interp  # noqa: F401,E402
from llmanim.spec import blocks_more as _blocks_more  # noqa: F401,E402
