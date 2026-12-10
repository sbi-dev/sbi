# Documentation

## Building and serving the documentation locally

From the repository root, build and serve the Sphinx documentation with live reload:

```bash
uv run --extra doc sphinx-autobuild docs docs/_build/html
```

This will automatically rebuild the documentation when you make changes and serve it locally (usually at `http://127.0.0.1:8000`).

Alternatively, for a one-time build and simple HTTP server:

```bash
uv run --extra doc sphinx-build -b html docs docs/_build/html
uv run --extra doc python -m http.server --bind 127.0.0.1 --directory docs/_build/html
```

Sphinx renders the Jupyter notebooks with their saved outputs.
