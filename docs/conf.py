import os

# nbsphinx needs the pandoc executable. pypandoc_binary ships one, so put it
# on PATH instead of installing pandoc with apt (unreliable on Read the Docs).
try:
    import pypandoc

    os.environ["PATH"] = (
        os.path.dirname(pypandoc.get_pandoc_path()) + os.pathsep + os.environ["PATH"]
    )
except (ImportError, OSError):
    pass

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
