"""Replace the '# ---- docs refresh' block at the end of docs/source/conf.py with the StatAnim-style (Read the Docs theme) block."""
import pathlib
p = pathlib.Path(__file__).parent / "source" / "conf.py"
s = p.read_text()
marker = "# ---- docs refresh"
if marker in s:
    s = s[: s.index(marker)].rstrip() + "\n"
s += '''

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
'''
p.write_text(s)
print("patched", p)
