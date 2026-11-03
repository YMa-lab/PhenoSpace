project = "PhenoSpace"
copyright = "2026, Zixiao Gao"
version = "1.0.0"
release = version

extensions = [
    "nbsphinx",
    "sphinx.ext.mathjax",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"


nbsphinx_execute = "never"
