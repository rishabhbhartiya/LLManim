# ---- MERGE into your existing docs/conf.py (keep your current autosummary / path setup) ----
extensions += [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
]
extensions = list(dict.fromkeys(extensions))   # de-dupe

html_theme = "furo"
html_title = "LLManim"
html_logo = "_static/llmanim-logo.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "source_repository": "https://github.com/rishabhbhartiya/LLManim",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {"color-brand-primary": "#7B1FA2", "color-brand-content": "#7B1FA2"},
    "dark_css_variables":  {"color-brand-primary": "#CE93D8", "color-brand-content": "#CE93D8"},
    "footer_icons": [{
        "name": "GitHub", "url": "https://github.com/rishabhbhartiya/LLManim",
        "html": "GitHub", "class": "",
    }],
}
autodoc_mock_imports = ["manim", "manimlib", "cairo", "pango"]   # so RTD builds without system deps
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": True, "show-inheritance": True}
napoleon_google_docstring = True
copybutton_prompt_text = r">>> |\$ "
copybutton_prompt_is_regexp = True
myst_enable_extensions = ["colon_fence"]
