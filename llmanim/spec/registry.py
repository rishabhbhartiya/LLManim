"""
Block registry: every kind of scene a spec can contain is declared here once,
with typed parameters. Validation, the JSON Schema, and the Markdown reference
are all generated from this single source of truth.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

REQUIRED = object()

KINDS = ("str", "int", "num", "bool", "list[str]", "list[num]", "list[int]",
         "matrix", "dict", "any")


@dataclass
class Param:
    name: str
    kind: str
    default: Any = REQUIRED
    doc: str = ""
    choices: Optional[tuple] = None
    min: Optional[float] = None
    max: Optional[float] = None

    @property
    def required(self) -> bool:
        return self.default is REQUIRED


@dataclass
class BlockDef:
    name: str
    doc: str
    params: List[Param]
    example: dict
    run: Callable
    group: str = "core"

    def param(self, name: str) -> Optional[Param]:
        return next((p for p in self.params if p.name == name), None)


BLOCKS: Dict[str, BlockDef] = {}

# Parameters every block accepts, in addition to its own.
COMMON_PARAMS = [
    Param("heading", "str", None, "Title shown at the top of the scene."),
    Param("narration", "str", None,
          "Voice-over text. Shown as a subtitle, sets the scene's duration, and is "
          "exported to the .srt file."),
    Param("hold", "num", 1.0, "Seconds to hold the finished scene.", min=0, max=60),
]


def block(name: str, doc: str, params: List[Param], example: dict, group: str = "core"):
    def deco(fn):
        BLOCKS[name] = BlockDef(name, doc, params, example, fn, group)
        return fn
    return deco


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def check_kind(kind: str, v) -> Optional[str]:
    if kind == "any":
        return None
    if kind == "str":
        if isinstance(v, str):
            return None
        if isinstance(v, bool):   # YAML 1.1 reads unquoted on/off/yes/no as booleans
            return ("must be text, but YAML read it as true/false - put quotes around words "
                    "like on, off, yes, no")
        if isinstance(v, (int, float)):
            return f"must be text - put quotes around it (\"{v}\")"
        return "must be text"
    if kind == "bool":
        return None if isinstance(v, bool) else "must be true or false"
    if kind == "int":
        return None if isinstance(v, int) and not isinstance(v, bool) else "must be a whole number"
    if kind == "num":
        return None if _is_num(v) else "must be a number"
    if kind == "dict":
        return None if isinstance(v, dict) else "must be an object/mapping"
    if kind.startswith("list["):
        if not isinstance(v, list):
            return "must be a list"
        inner = kind[5:-1]
        for i, item in enumerate(v):
            e = check_kind(inner, item)
            if e:
                return f"item {i} {e}"
        return None
    if kind == "matrix":
        if not (isinstance(v, list) and v and all(isinstance(r, list) and r for r in v)):
            return "must be a list of rows (lists of numbers)"
        w = len(v[0])
        for i, r in enumerate(v):
            if len(r) != w:
                return f"row {i} has {len(r)} values but row 0 has {w}"
            if not all(_is_num(x) for x in r):
                return f"row {i} must contain only numbers"
        return None
    return None


def validate_block(index: int, d: dict, extra_checks: bool = True) -> List[str]:
    """Validate one scene dict; returns error strings (empty list = valid)."""
    where = f"scenes[{index}]"
    if not isinstance(d, dict):
        return [f"{where}: each scene must be an object with a 'type'"]
    t = d.get("type")
    if t is None:
        return [f"{where}: missing 'type' (one of: {', '.join(sorted(BLOCKS))})"]
    if t not in BLOCKS:
        close = difflib.get_close_matches(str(t), BLOCKS, n=2)
        hint = f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else \
            f" Available: {', '.join(sorted(BLOCKS))}"
        return [f"{where}: unknown scene type {t!r}.{hint}"]
    bd = BLOCKS[t]
    where = f"{where} ({t})"
    errs: List[str] = []
    allowed = {p.name: p for p in bd.params + COMMON_PARAMS}
    for key in d:
        if key != "type" and key not in allowed:
            close = difflib.get_close_matches(key, allowed, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else f" Allowed: {', '.join(allowed)}"
            errs.append(f"{where}: unknown field {key!r}.{hint}")
    for p in bd.params:
        if p.name not in d:
            if p.required:
                errs.append(f"{where}: missing required field {p.name!r} ({p.kind}). {p.doc}")
            continue
        v = d[p.name]
        if v is None and not p.required:
            continue
        e = check_kind(p.kind, v)
        if e:
            errs.append(f"{where}: {p.name!r} {e}")
            continue
        if p.choices is not None and v not in p.choices:
            errs.append(f"{where}: {p.name!r} must be one of {list(p.choices)}, got {v!r}")
        if _is_num(v):
            if p.min is not None and v < p.min:
                errs.append(f"{where}: {p.name!r} must be >= {p.min}")
            if p.max is not None and v > p.max:
                errs.append(f"{where}: {p.name!r} must be <= {p.max}")
    for p in COMMON_PARAMS:
        if p.name in d and d[p.name] is not None:
            e = check_kind(p.kind, d[p.name])
            if e:
                errs.append(f"{where}: {p.name!r} {e}")
    if not errs and extra_checks:
        validator = _VALIDATORS.get(t)
        if validator:
            errs += [f"{where}: {m}" for m in validator(filled(d))]  # defaults filled in
    return errs


_VALIDATORS: Dict[str, Callable[[dict], List[str]]] = {}


def cross_check(name: str):
    """Register a cross-field validator: fn(scene_dict) -> list of messages."""
    def deco(fn):
        _VALIDATORS[name] = fn
        return fn
    return deco


_PREFLIGHT: Dict[str, Callable[[dict, Any], List[str]]] = {}


def preflight_check(name: str):
    """Register fn(scene_dict, base_dir) -> messages, run before rendering starts
    (for things that depend on the file system or optional packages)."""
    def deco(fn):
        _PREFLIGHT[name] = fn
        return fn
    return deco


def preflight(spec: dict, base_dir) -> List[str]:
    errs: List[str] = []
    for i, d in enumerate(spec.get("scenes", [])):
        fn = _PREFLIGHT.get(d.get("type"))
        if fn:
            errs += [f"scenes[{i}] ({d['type']}): {m}" for m in fn(d, base_dir)]
    return errs


def filled(d: dict) -> dict:
    """Scene dict with defaults filled in for every optional parameter."""
    bd = BLOCKS[d["type"]]
    out = {}
    for p in bd.params + COMMON_PARAMS:
        if p.name in d and d[p.name] is not None:
            out[p.name] = d[p.name]
        elif not p.required:
            out[p.name] = p.default
    return out
