"""Matplotlib visualisation for planar (z = const) meshes."""
import numpy as np
import matplotlib.pyplot as plt

from .singularities import triangle_cross_vectors


def plot_planar(result, sing=None, ax=None, cross_scale=0.45, norm_colors=True, title=None):
    pd1, pd2, nrm = triangle_cross_vectors(result)
    pts = None if sing is None else (sing.position, sing.index)
    return plot_planar_vectors(result.fem.mesh, pd1, pd2, nrm if norm_colors else None,
                               {"GL singularities": pts} if pts else None, ax, cross_scale,
                               title or f"cross field, eps={result.eps:.3g}")


def plot_planar_vectors(mesh, pd1, pd2, norm=None, markers=None, ax=None, cross_scale=0.45,
                        title=None):
    """markers: {label: (positions (k,3), index (k,))}; +1/4 -> circle, -1/4 -> square."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    cen = mesh.triangle_centroids()
    nrm = norm
    if nrm is not None:
        ax.tripcolor(mesh.V[:, 0], mesh.V[:, 1], mesh.F, facecolors=nrm, cmap="viridis",
                     vmin=0, vmax=1, edgecolors="none", alpha=0.7)
    ax.triplot(mesh.V[:, 0], mesh.V[:, 1], mesh.F, color="k", lw=0.15)
    L = cross_scale * mesh.h
    for d in (pd1, pd2):
        for sgn in (1, -1):
            seg = cen + sgn * L * d
            ax.plot(np.stack([cen[:, 0], seg[:, 0]]), np.stack([cen[:, 1], seg[:, 1]]),
                    color="crimson", lw=0.7)
    styles = [("o", "blue", 11), ("D", "limegreen", 8), ("s", "darkorange", 14)]
    for (label, (pos, idx)), (mk, col, ms) in zip((markers or {}).items(), styles):
        if len(pos) == 0:
            continue
        pos, idx = np.asarray(pos), np.asarray(idx)
        face = np.where(idx > 0, "none", col)
        for p, f in zip(pos, face):
            ax.plot(p[0], p[1], mk, ms=ms, mfc=f, mec=col, mew=2)
        ax.plot([], [], mk, mfc="none", mec=col, mew=2, label=f"{label} ({len(pos)})")
    if markers:
        ax.legend(loc="upper right", fontsize=8)
    ax.set_aspect("equal")
    ax.set_title(title or "cross field")
    return ax
