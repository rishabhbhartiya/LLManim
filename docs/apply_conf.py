"""Replace the '# ---- docs refresh' block at the end of docs/source/conf.py with the v3 block."""
import pathlib
p = pathlib.Path(__file__).parent / "source" / "conf.py"
s = p.read_text()
marker = "# ---- docs refresh"
if marker in s:
    s = s[: s.index(marker)].rstrip() + "\n"
s += '''

# ---- docs refresh (v3): Furo + sphinx-design, project logo, violet/cyan/amber palette ----
extensions = list(dict.fromkeys(list(extensions) + [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_design",
    "sphinx_copybutton",
]))
html_theme = "furo"
html_title = "LLManim"
html_favicon = "_static/favicon.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "light_logo": "llmanim-logo.svg",
    "dark_logo": "llmanim-logo.svg",
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/rishabhbhartiya/LLManim",
    "source_branch": "main",
    "source_directory": "docs/source/",
    "light_css_variables": {"color-brand-primary": "#6D4AFF", "color-brand-content": "#6D4AFF"},
    "dark_css_variables": {"color-brand-primary": "#A18BFF", "color-brand-content": "#A18BFF"},
}
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": True, "show-inheritance": True}
napoleon_google_docstring = True
copybutton_prompt_text = r">>> |\\$ "
copybutton_prompt_is_regexp = True
'''
p.write_text(s)
print("patched", p)
