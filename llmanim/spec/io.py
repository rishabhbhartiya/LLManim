"""Loading and validating specs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Union

from llmanim.spec import registry as R
from llmanim.spec.schema import FORMATS

TOP_KEYS = {"title", "format", "background", "pace", "scenes"}


class SpecError(ValueError):
    """Raised when a spec is invalid. ``.errors`` holds every problem found."""

    def __init__(self, errors: List[str]):
        self.errors = list(errors)
        super().__init__("Invalid spec:\n  - " + "\n  - ".join(self.errors))


def load_spec(source: Union[str, Path, dict]) -> dict:
    """Load a spec from a dict, a .json/.yaml/.yml file path, or raw JSON/YAML text."""
    if isinstance(source, dict):
        return source
    text, is_file = None, False
    p = Path(str(source)) if len(str(source)) < 1024 else None
    if p is not None and p.suffix.lower() in {".json", ".yaml", ".yml"}:
        if not p.exists():
            raise SpecError([f"spec file not found: {p}"])
        text, is_file = p.read_text(encoding="utf-8"), True
    else:
        text = str(source)
    try:
        if is_file and p.suffix.lower() == ".json" or text.lstrip().startswith(("{", "[")):
            data = json.loads(text)
        else:
            import yaml
            data = yaml.safe_load(text)
    except Exception as exc:  # noqa: BLE001
        msg = f"could not parse spec: {exc}"
        if "mapping values are not allowed" in str(exc):
            msg += ("\n  hint: a value containing a colon followed by a space (like 'one: two') must be quoted - "
                    "wrap the whole text in double quotes, e.g.  narration: \"Three jobs: one, two, three.\"")
        elif "found character '\\t'" in str(exc):
            msg += "\n  hint: YAML does not allow tab characters for indentation; use spaces"
        raise SpecError([msg]) from exc
    if not isinstance(data, dict):
        raise SpecError(["the spec must be an object with a 'scenes' list"])
    return data


def validate_spec(spec: dict) -> List[str]:
    """Return a list of problems (empty if valid). Never raises."""
    import llmanim.spec  # noqa: F401  ensure blocks are registered

    errs: List[str] = []
    if not isinstance(spec, dict):
        return ["the spec must be an object with a 'scenes' list"]
    for k in spec:
        if k not in TOP_KEYS:
            errs.append(f"unknown top-level field {k!r} (allowed: {', '.join(sorted(TOP_KEYS))})")
    if "title" in spec and not isinstance(spec["title"], str):
        errs.append("'title' must be text")
    if spec.get("format", "landscape") not in FORMATS:
        errs.append(f"'format' must be one of {list(FORMATS)}")
    pace = spec.get("pace", 1.0)
    if not R._is_num(pace) or not (0.25 <= pace <= 4):
        errs.append("'pace' must be a number between 0.25 and 4")
    bg = spec.get("background", "#1E1E2E")
    if not (isinstance(bg, str) and bg.startswith("#") and len(bg) in (4, 7)):
        errs.append("'background' must be a hex colour like '#1E1E2E'")
    scenes = spec.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        errs.append("'scenes' must be a non-empty list")
        return errs
    for i, d in enumerate(scenes):
        errs += R.validate_block(i, d)
    return errs
