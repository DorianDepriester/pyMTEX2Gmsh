"""Matplotlib visualization of a Gmsh mesh file (``.msh``) written by ``GmshGeo.mesh``."""

from __future__ import annotations

from .gmsh_runner import read_surface_mesh


def plot_mesh(filepath, ax=None, output_file=None, cmap="tab20", linewidth=0.3, legend=False, dpi=150, top_view=True, show_axes=False):
    """Plot the mesh stored in ``filepath`` (e.g. written by :meth:`mtex2gmsh.GmshGeo.mesh`).

    Surface elements are filled and colored by physical group (i.e. by grain);
    3D meshes are shown projected on the XY plane. 1D elements (if any) are
    drawn as lines. Quadratic elements are rendered through their corner nodes.

    Parameters
    ----------
    filepath : str
        Path of the ``.msh`` file to read (with the Gmsh SDK).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created by default.
    output_file : str, optional
        If given (e.g. ``'mesh.png'``), the figure is exported to that file
        (format inferred from the extension: PNG, SVG, PDF, ...).
    cmap : str, optional
        Matplotlib colormap used to color the physical groups, by default
        ``'tab20'``.
    linewidth : float, optional
        Width of the element edges, by default 0.3.
    legend : bool, optional
        If True, add a legend with the physical group names, by default
        False.
    dpi : int, optional
        Resolution of the exported figure, by default 150.
    top_view : bool, optional
        For 3D meshes, show only the top faces of the outer skin (all nodes
        at max z), so the back faces (z=0) of e.g. the medium are not drawn
        over the ROI; ``False`` shows the whole skin. By default True.
    show_axes : bool, optional
        If True, keep the matplotlib axes visible, by default False.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the mesh.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    _, groups = read_surface_mesh(filepath, top_view=top_view)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.figure
    cmap_obj = plt.get_cmap(cmap)
    for i, (label, polygons, lines) in enumerate(groups):
        if polygons:
            ax.add_collection(
                PolyCollection(
                    polygons,
                    facecolor=cmap_obj(i % cmap_obj.N),
                    edgecolor="k",
                    linewidth=linewidth,
                    label=label,
                )
            )
        for line in lines:
            ax.plot(line[:, 0], line[:, 1], color="k", linewidth=0.8)
    ax.autoscale(tight=True)
    if not show_axes:
        ax.set_axis_off()
    ax.set_aspect("equal")
    if legend:
        ax.legend(fontsize="x-small")
    if output_file:
        fig.savefig(output_file, dpi=dpi, bbox_inches="tight")
    return ax
