"""Sphinx configuration for the MTEX2Gmsh documentation (built on ReadTheDocs)."""

import os
import tomllib

HERE = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(HERE, "..", "pyproject.toml"), "rb") as f:
    _meta = tomllib.load(f)["project"]

project = "MTEX2Gmsh for Python"
author = "Dorian Depriester"
copyright = "2025, Dorian Depriester"
version = _meta["version"]
release = _meta["version"]

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",  # parses the NumPy-style docstrings
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_gallery.gen_gallery",
    "sphinx_rtd_dark_mode",  # toggleable dark theme on the RTD theme
    "sphinx_copybutton",  # "copy" button on every code block
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

language = "en"

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
    "substitution",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

html_theme = "sphinx_rtd_theme"
# dark theme by default (the visitor can still toggle to light in the footer)
default_dark_mode = True
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_logo = "logos/Logo-titanium-large.png"

sphinx_gallery_conf = {
    # ../examples holds the complete example script (copied, not executed:
    # it runs several heavy meshes); docs/examples holds the short examples
    # executed at build time (filename_pattern).
    "examples_dirs": ["../examples", "examples"],
    "gallery_dirs": ["auto_examples", "auto_gallery"],
    "filename_pattern": "/plot_",
    "within_subsection_order": "FileNameSortKey",
    "backreferences_dir": "gen_modules/backreferences",
    "doc_module": ("mtex2gmsh",),
    "reference_url": {"mtex2gmsh": None},
    "matplotlib_animations": False,
}
