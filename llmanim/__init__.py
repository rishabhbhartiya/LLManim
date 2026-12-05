"""LLManim - reusable Manim components for LLM and Transformer explainer videos."""

from __future__ import annotations

try:  # single source of truth: the version in pyproject.toml
    from importlib.metadata import PackageNotFoundError, version as _version

    try:
        __version__ = _version("llmanim")
    except PackageNotFoundError:  # running from a source tree that isn't installed
        __version__ = "0.0.0+local"
except ImportError:  # pragma: no cover
    __version__ = "0.0.0+local"

from llmanim.base.tex import (  # noqa: E402
    configure_from_env as _configure_from_env,
    get_latex_mode,
    is_fallback_active,
    latex_available,
    latex_to_unicode,
    set_latex_mode,
)

__all__ = [
    "__version__",
    "set_latex_mode",
    "get_latex_mode",
    "is_fallback_active",
    "latex_available",
    "latex_to_unicode",
]

# Auto-detect LaTeX; fall back to Pango/Unicode rendering when it is missing.
# Override with the env var LLMANIM_LATEX=on|off|auto or llmanim.set_latex_mode().
_configure_from_env()
