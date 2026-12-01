# Meshing options

`GmshGeo.mesh(filepath, *, element_size=0.0, ...)` writes the geometry to a
temporary `.geo` file, executes it with the Gmsh SDK and saves the mesh at
`filepath` (format inferred from the extension: `.msh`, `.inp` for Abaqus,
...). All the meshing options below are keyword-only arguments of
{meth}`mtex2gmsh.GmshGeo.mesh`, documented in its docstring. If `filepath`
ends with `.geo`, only the geometry file is written (`savegeo` does exactly
that).

| Option | Default | Description |
| --- | --- | --- |
| `element_size` | EBSD resolution | Element size |
| `thickness` | `element_size` | Extrusion thickness (3D meshes) |
| `gradient` | 0 | Size gradient: `size = element_size + gradient * d`, `d` = distance to the nearest grain boundary |
| `element_type` | `'Wedge'` | `'Wedge'`, `'Hex'`, `'Tet'`, `'Tri'`, `'Quad'`, `'HexOnly'`, `'QuadOnly'` (aliases `'Tetrahedron'`, `'Brick'`, `'Triangular'`, `'Quadrangular'`, ... accepted) |
| `element_order` | 1 | 1 = linear, 2 = quadratic elements |
| `curvature` | 0 | If > 0, size from local curvature (`curvature` nodes per 2π) |
| `medium` | `(0,0,0)` | `(dx, dy[, dz])` embeds the ROI in a surrounding medium (tetrahedra) |
| `medium_element_size` | auto | Element size at the corners of the medium |
| `grain_prefix` | `'Grain_'` | Prefix of the physical group names; empty string for plain numbering |
| `verbosity` | 4 | Gmsh verbosity (0–10) |
| `partition` | 0 | Create this many mesh partitions (parallel computing) |
| `periodic` | `'none'` | `'x'`, `'y'`, `'both'` for periodic boundary conditions |
| `local_size` | None | A `LocalSize` object for per-grain element sizes/gradients |
| `layers` | 1 | Number of element layers through the thickness |
| `grain_boundaries_only` | False | Mesh only the grain boundaries (surfacic mesh) |
| `externalize_gbs` | `''` | Also write a surfacic grain-boundary-only mesh at this path |

## Examples

```python
# 2D triangular mesh with a prescribed element size
G.mesh('tri.msh', element_type='Tri', element_size=100)

# Size gradient: element size = s + k * d, d = distance to the nearest grain boundary
G.mesh('sizeGradient.msh', element_type='Tri', element_size=50, gradient=0.5)

# Curvature-based element size (5 nodes per 2*pi)
G.mesh('curvature.msh', element_type='Tri', element_size=50, curvature=5)

# Hexahedron-dominated 3D mesh, quadratic elements
G.mesh('brick-quadratic.msh', element_type='Hex', element_order=2, element_size=100)

# Periodic mesh along X
G.mesh('Periodic-x.msh', element_type='Tri', element_size=100, periodic='x')

# Embed the ROI in a surrounding medium (tetrahedra there)
roi = G.size().roi
G.mesh('medium.msh', element_type='Tet', element_size=100,
       medium=(roi[0] * 1.4, roi[1] * 1.4, 100), medium_element_size=200)

# Local element size in specific grains
ls = LocalSize([5, 7], 30, 0.5)  # size 30 at boundaries, slope 0.5, in grains 5 and 7
G.mesh('localSize.msh', element_type='Tri', element_size=100, local_size=ls)
```

These are exercised (in a lighter form, on the `small` dataset) in
{doc}`/auto_gallery/plot_size_control` and in {doc}`/auto_examples/example`.

## Visualizing the mesh

`mtex2gmsh.plot_mesh(filepath, output_file=...)` reads a `.msh` file written by
`mesh()` and draws it with matplotlib: surface elements are filled and colored
by physical group (i.e. by grain); 3D meshes are shown projected on the XY
plane — by default only the **top faces** (`top_view=True`), so the back faces
(z=0, e.g. of a `medium`) do not cover the ROI; pass `top_view=False` to draw
the whole outer skin. Passing `output_file` exports the figure (PNG, SVG, PDF —
format inferred from the extension):

```python
G.mesh('small_tri.msh', element_type='Tri', element_size=100)
plot_mesh('small_tri.msh', output_file='small_tri.png')   # export a PNG
plot_mesh('small_tri.msh')                                # interactive plot
```

See the executed examples {doc}`/auto_gallery/plot_quickstart` (2D),
{doc}`/auto_gallery/plot_element_type` (3D) and
{doc}`/auto_gallery/plot_titanium_medium` (mesh with a surrounding medium),
all drawn with `plot_mesh`.

## Physical groups

Each grain is written as a Gmsh *physical group* named `<grain_prefix><id>`
(`Grain_1`, `Grain_2`, ... by default), so the FEM code can map mesh elements to
grains. Use `grain_prefix=''` for plain numbering. Grain properties (ids, phases,
Euler orientations) can be exported with `G.export_grain_props('grains.csv')`
(PRISMS-Plasticity format available as well).
