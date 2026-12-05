"""Generate a JSON Schema and a Markdown reference from the block registry."""

from __future__ import annotations

import json
from typing import Any, Dict

from llmanim.spec import registry as R

FORMATS = ("landscape", "vertical", "square")


def _kind_schema(kind: str) -> Dict[str, Any]:
    simple = {"str": {"type": "string"}, "int": {"type": "integer"}, "num": {"type": "number"},
              "bool": {"type": "boolean"}, "dict": {"type": "object"}, "any": {}}
    if kind in simple:
        return dict(simple[kind])
    if kind == "matrix":
        return {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}
    inner = kind[5:-1]
    return {"type": "array", "items": _kind_schema(inner)}


def _param_schema(p: R.Param) -> Dict[str, Any]:
    s = _kind_schema(p.kind)
    if p.doc:
        s["description"] = p.doc
    if p.choices:
        s["enum"] = list(p.choices)
    if p.min is not None:
        s["minimum"] = p.min
    if p.max is not None:
        s["maximum"] = p.max
    if not p.required and p.default is not None:
        s["default"] = p.default
    return s


def json_schema() -> Dict[str, Any]:
    one_of = []
    for bd in R.BLOCKS.values():
        props = {"type": {"const": bd.name}}
        for p in bd.params + R.COMMON_PARAMS:
            props[p.name] = _param_schema(p)
        one_of.append({
            "title": bd.name,
            "description": bd.doc,
            "type": "object",
            "properties": props,
            "required": ["type"] + [p.name for p in bd.params if p.required],
            "additionalProperties": False,
        })
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "LLManim video spec",
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Video title (used for the file name)."},
            "format": {"enum": list(FORMATS), "default": "landscape"},
            "background": {"type": "string", "default": "#1E1E2E",
                           "description": "Background colour (hex)."},
            "pace": {"type": "number", "default": 1.0, "minimum": 0.25, "maximum": 4,
                     "description": "Narration speed multiplier."},
            "scenes": {"type": "array", "minItems": 1, "items": {"oneOf": one_of}},
        },
        "required": ["scenes"],
        "additionalProperties": False,
    }


def markdown_reference() -> str:
    lines = ["# LLManim scene reference", "",
             "A video spec is a JSON/YAML object: `title`, `format` (landscape | vertical | square),",
             "`background`, `pace`, and a list of `scenes`. Every scene has a `type` plus the fields below.",
             "All scenes also accept: " + ", ".join(f"`{p.name}`" for p in R.COMMON_PARAMS) + ".", ""]
    groups: Dict[str, list] = {}
    for bd in R.BLOCKS.values():
        groups.setdefault(bd.group, []).append(bd)
    for g, items in groups.items():
        lines += [f"## {g.title()} scenes", ""]
        for bd in items:
            lines += [f"### `{bd.name}`", "", bd.doc, "", "| field | type | default | description |",
                      "|---|---|---|---|"]
            for p in bd.params:
                default = "**required**" if p.required else (f"`{p.default}`" if p.default is not None else "-")
                doc = p.doc + (f" One of: {', '.join(map(str, p.choices))}." if p.choices else "")
                lines.append(f"| `{p.name}` | {p.kind} | {default} | {doc} |")
            lines += ["", "```json", json.dumps(bd.example, indent=2, ensure_ascii=False), "```", ""]
    return "\n".join(lines)
