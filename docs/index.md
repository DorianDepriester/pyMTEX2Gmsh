# MTEX2Gmsh for Python

[![tests](https://github.com/DorianDepriester/pyMTEX2Gmsh/actions/workflows/tests.yml/badge.svg)](https://github.com/DorianDepriester/pyMTEX2Gmsh/actions/workflows/tests.yml)
[![Documentation Status](https://readthedocs.org/projects/pymtex2gmsh/badge/?version=latest)](https://pymtex2gmsh.readthedocs.io/)
[![JOSS](https://joss.theoj.org/papers/10.21105/joss.02094/status.svg)](https://doi.org/10.21105/joss.02094)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24720819.svg)](https://doi.org/10.5281/zenodo.24720819)

Generate a conforming mesh from EBSD data processed with Python and MTEX.

**MTEX2Gmsh** (Python package `mtex2gmsh`, this repository `pyMTEX2Gmsh`) is a 100% Python port of the Matlab toolbox
[MTEX2Gmsh](https://github.com/DorianDepriester/MTEX2Gmsh) (Depriester & Kubler, JOSS 2020, [doi:10.21105/joss.02094](https://doi.org/10.21105/joss.02094)). It
converts grains reconstructed with the [Python port of MTEX](https://pypi.org/project/mtex/) (`pip install mtex`) into a
Gmsh-readable geometry, then meshes it with [Gmsh](https://gmsh.info) through its official Python SDK
(`pip install gmsh`) — no Matlab, no external binary required.

It is intended to perform Finite Element Analysis (FEA) at grain scale on polycrystals imaged by EBSD.

The examples of this documentation are **executed at build time** (with [Sphinx-Gallery](https://sphinx-gallery.github.io/)),
so the outputs and figures you see are really produced by the code shown.

## Quickstart

```python
import mtex
from mtex2gmsh import GmshGeo

ebsd = mtex.mtexdata('small')              # example dataset shipped with MTEX
grains = mtex.calcGrains(ebsd[ebsd.isIndexed])

G = GmshGeo(grains)                        # Gmsh-readable description of the grains
G.mesh('small.msh')                        # 3D mesh of linear wedge elements (default)
G.mesh('small_tri.msh', element_type='Tri', element_size=100)   # 2D triangular mesh
```

See {doc}`quickstart` for a guided tour and {doc}`auto_gallery/index` for the executed examples.

```{toctree}
:caption: User guide
:maxdepth: 2

installation
quickstart
meshing
geometry
auto_gallery/index
auto_examples/index
```

```{toctree}
:caption: Reference
:maxdepth: 2

api
citation
```
