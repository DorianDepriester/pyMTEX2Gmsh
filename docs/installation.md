# Installation

## From PyPI

```bash
pip install mtex2gmsh   # everything included: mtex, numpy, scipy, Gmsh SDK, matplotlib
```

Requirements: **Python >= 3.12** (required by `mtex` 1.0).

Optional extras:

```bash
pip install "mtex2gmsh[test]"   # pytest, to run the test suite
pip install "mtex2gmsh[doc]"    # Sphinx + sphinx-gallery, to build this documentation
```

## From source

```bash
git clone https://github.com/DorianDepriester/pyMTEX2Gmsh.git
cd pyMTEX2Gmsh
pip install -e .[test,doc]
```

## Headless systems (servers, CI, ReadTheDocs)

The Gmsh Python SDK dynamically loads OpenGL libraries. On a machine without a
display (CI runner, container, ReadTheDocs build), install the GL libraries:

```bash
# Debian/Ubuntu
sudo apt-get install -y libgl1 libglu1-mesa
```

No X server is needed: `GmshGeo.mesh()` only uses the Gmsh *meshing* kernel, it
never opens a GUI window.

## Build the documentation locally

```bash
pip install -r docs/requirements.txt   # same requirements as the ReadTheDocs build
sphinx-build -b html docs docs/_build/html
# then open docs/_build/html/index.html
```

The examples in `docs/examples/` (files named `plot_*.py`) are executed during
the build by Sphinx-Gallery; `examples/example.py` is only copied into the
gallery, not executed.
