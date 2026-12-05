import os
import sys
sys.path.insert(0, os.path.abspath('../..'))

project = 'LLManim'
copyright = '2026, Rishabh Bhartiya'
author = 'Rishabh Bhartiya'
try:  # single source of truth: the version in pyproject.toml
    from importlib.metadata import version as _version
    release = _version('llmanim')
except Exception:  # pragma: no cover - building docs from an uninstalled tree
    release = '0.0.0'
version = '.'.join(release.split('.')[:2])

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.autosummary',
    'sphinx.ext.viewcode',
    'myst_parser',
]
autosummary_generate = True
templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

html_theme = 'furo'
html_static_path = ['_static']


# ---- docs refresh (v4): Read the Docs theme, same layout as StatAnim ----
html_theme = "sphinx_rtd_theme"
html_logo = "_static/llmanim-logo.svg"
html_favicon = "_static/favicon.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {}
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": True, "show-inheritance": True}
napoleon_google_docstring = True
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "generated", "_visuals",
                    "colors.md", "components.md", "scenes.md", "structure.md"]
