# MTEX2Gmsh for Python

[![PyPI Version](https://img.shields.io/pypi/v/mtex2gmsh)](https://pypi.org/project/mtex2gmsh/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/mtex2gmsh)](https://pypi.org/project/mtex2gmsh/)
[![tests](https://github.com/DorianDepriester/pyMTEX2Gmsh/actions/workflows/tests.yml/badge.svg)](https://github.com/DorianDepriester/pyMTEX2Gmsh/actions/workflows/tests.yml)
[![Documentation Status](https://readthedocs.org/projects/pymtex2gmsh/badge/?version=latest)](https://pymtex2gmsh.readthedocs.io/)
[![JOSS](https://joss.theoj.org/papers/10.21105/joss.02094/status.svg)](https://doi.org/10.21105/joss.02094)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24720819.svg)](https://doi.org/10.5281/zenodo.24720819)



Generate a conforming mesh from EBSD data processed with Python and MTEX.

**MTEX2Gmsh** (Python package `mtex2gmsh`, this repository `pyMTEX2Gmsh`) is a 100% Python port of the Matlab toolbox
[MTEX2Gmsh](https://github.com/DorianDepriester/MTEX2Gmsh) (Depriester & Kubler,
JOSS 2020, [doi:10.21105/joss.02094](https://doi.org/10.21105/joss.02094)). It
converts grains reconstructed with the [Python port of
MTEX](https://pypi.org/project/mtex/) (`pip install mtex`) into a Gmsh-readable
geometry, then meshes it with [Gmsh](https://gmsh.info) through its official
Python SDK (`pip install gmsh`) — no Matlab, no external binary required.

It is intended to perform Finite Element Analysis (FEA) at grain scale on
polycrystals imaged by EBSD.

📖 **Documentation (with executed examples): <https://pymtex2gmsh.readthedocs.io/>**

## Install

```bash
pip install mtex2gmsh   # everything included: mtex, numpy, scipy, Gmsh SDK, matplotlib
```

Requirements: Python >= 3.12 (required by `mtex` 1.0). On headless machines, also
install the GL libraries used by the Gmsh SDK (`sudo apt-get install libgl1 libglu1-mesa`).

## Quickstart

```python
import mtex
from mtex2gmsh import GmshGeo, plot_mesh

ebsd = mtex.mtexdata('small')              # example dataset shipped with MTEX
grains = mtex.calcGrains(ebsd[ebsd.isIndexed])

G = GmshGeo(grains)                        # Gmsh-readable description of the grains
print(G.size())                            # number of grains and ROI size

G.mesh('small.msh')                        # 3D mesh of linear wedge elements (default)
G.mesh('small_tri.msh', element_type='Tri', element_size=100)   # 2D triangular mesh
plot_mesh('small_tri.msh', output_file='small_tri.png')   # visualize the mesh, export a PNG
G.savegeo('geometry.geo')                  # dump only the Gmsh geometry
G.export_grain_props('grains.csv')         # grain ids, phases, Euler orientations

G.plot()   # plot the B-spline geometry (matplotlib)
```

A complete runnable script is provided in [`examples/example.py`](examples/example.py);
the full documentation (installation, all meshing options, API reference, executed
examples) lives in [`docs/`](docs/) and is built with Sphinx on
[ReadTheDocs](https://pymtex2gmsh.readthedocs.io/).

## Matlab vs Python implementation for MTEX2Gmsh

Beside the obvious advantage of a free-to-use language, such as Python, compared to the proprietary Matlab language, this Python port was benchmarked against the original Matlab toolbox
[MTEX2Gmsh](https://github.com/DorianDepriester/MTEX2Gmsh) on the four example
datasets shipped with MTEX (`small`, `aachen`, `titanium`, `twins`), timing each
step of the pipeline (loading the EBSD data, grain reconstruction with
`calcGrains`, conversion of `grain2d` to `GmshGeo`, and meshing with `G.mesh`).

The results show that:

- converting the grains (`grain2d` → `GmshGeo`) is **about 20× faster** in Python;
- meshing is **about 2× faster** in Python.

The raw performance of the underlying (py)MTEX library is documented
[on the MTEX website](https://mtex-toolbox.github.io/speed).

## Citation

If you use **pyMTEX2Gmsh**, please cite **both** references:

1. the original paper (Depriester & Kubler, JOSS 2020, [doi:10.21105/joss.02094](https://doi.org/10.21105/joss.02094));
2. this Python port (Depriester, Zenodo 2026, [doi:10.5281/zenodo.24720819](https://doi.org/10.5281/zenodo.24720819)).

See [CITATION.cff](CITATION.cff), which GitHub picks up for its “Cite this repository” button, and the
[citation page](https://pymtex2gmsh.readthedocs.io/en/latest/citation.html) for ready-to-use BibTeX entries.

## License

MIT (see [LICENSE](LICENSE)).
