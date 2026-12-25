"""Index of cross-field singularities from the contour integral vs. zero search.

For every case:
  * zeros    : find_singularities (zero of the affine field inside a triangle)
  * winding  : vertex_winding_indices (discrete (1/2pi) \u222e d\u03b8_f over the barycentric dual
               cell of each interior vertex, plus curvature correction)
Both should give the same singularities and the same total index (= chi for closed / planar
domains, with boundary corners added in the planar case).

Output: printed comparison and figures winding_planar.png, winding_sphere.png.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crossfield import (TriMesh, solve_cross_field, find_singularities, all_singularities,
                        triangulate_polygon, circle_loop, rectangle_loop)
from crossfield.geometry import icosphere
from crossfield.singularities import vertex_winding_indices
from crossfield.viz import plot_planar_vectors

OUT = Path(__file__).resolve().parent
WIND_TOL = 0.1          # |index| above this is a zero, the rest is curvature noise
L_SHAPE = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]


def wedge(angle_deg):
    a = np.deg2rad(angle_deg)
    return np.array([[0.0, 0.0], [1.0, 0.0], [np.cos(a), np.sin(a)]])


PLANAR = {
    "disk": (circle_loop(radius=1.0, n=80), [], 0.08, 0.16),
    "square": (rectangle_loop(0, 0, 2, 2), [], 0.1, 0.2),
    "L-shape": (np.array(L_SHAPE, float), [], 0.1, 0.2),
    "annulus": (circle_loop(radius=1.0, n=80), [circle_loop(radius=0.4, n=32)], 0.1, 0.2),
    "wedge 18deg": (wedge(18.0), [], 0.05, 0.1),
}


def compare(name, mesh, res, planar):
    zeros = find_singularities(res)
    idx, bd = vertex_winding_indices(res)
    inner = ~bd
    nz = np.where(inner & (np.abs(np.nan_to_num(idx)) > WIND_TOL))[0]
    print(f"\n=== {name}: triangles={len(mesh.F)}, chi={mesh.euler_characteristic}")
    print(f"  zeros (find_singularities): {len(zeros)}, index sum {zeros.index.sum():+.4f}")
    print(f"  winding, interior vertices: {len(nz)} nonzero, index sum "
          f"{np.nansum(idx[inner]):+.4f}")
    if planar:
        allsing = all_singularities(res)
        print(f"  boundary corners: {len(allsing.corner_ids)}, index sum "
              f"{allsing.corner_index.sum():+.4f}")
        print(f"  total (winding interior + corners) = "
              f"{np.nansum(idx[inner]) + allsing.corner_index.sum():+.4f}")
    if len(nz) and len(zeros):
        P = mesh.V[nz]
        d = np.linalg.norm(P[:, None] - zeros.position[None], axis=2)
        print(f"  nearest zero to each winding vertex: max distance {d.min(axis=1).max():.3e}"
              f"  (h = {mesh.h:.3f})")
        for v, i in zip(nz, idx[nz]):
            print(f"      vertex {v}: index {i:+.4f} at ({mesh.V[v, 0]:+.3f}, {mesh.V[v, 1]:+.3f})")
    return zeros, idx, nz


def run_planar():
    cases = []
    for name, (outer, holes, h, eps_h) in PLANAR.items():
        V, F = triangulate_polygon(outer, holes, h=h, min_angle=20.0)
        mesh = TriMesh.from_arrays(V, F)
        res = solve_cross_field(mesh, eps=eps_h)
        zeros, idx, nz = compare(name, mesh, res, planar=True)
        cases.append((name, mesh, res, zeros, idx, nz))

    n = len(cases)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, mesh, res, zeros, idx, nz) in zip(axes.ravel(), cases):
        ax.axis("on")
        from crossfield.singularities import triangle_cross_vectors
        pd1, pd2, _ = triangle_cross_vectors(res)
        wind = (mesh.V[nz], idx[nz]) if len(nz) else (np.zeros((0, 3)), np.zeros(0))
        plot_planar_vectors(mesh, pd1, pd2, None,
                            {"zeros (find)": (zeros.position, zeros.index),
                             "winding (contour)": wind},
                            ax, 0.45, f"{name}")
    plt.tight_layout()
    fig.savefig(OUT / "winding_planar.png", dpi=90)
    print("\nsaved", OUT / "winding_planar.png")


def run_sphere():
    V, F = icosphere(3)
    mesh = TriMesh.from_arrays(V, F)
    res = solve_cross_field(mesh, eps=0.15)
    zeros, idx, nz = compare("sphere", mesh, res, planar=False)

    fig = plt.figure(figsize=(12, 6))
    for k, (elev, azim) in enumerate([(20, 30), (20, 120)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.plot_trisurf(mesh.V[:, 0], mesh.V[:, 1], mesh.V[:, 2], triangles=mesh.F,
                        color="0.9", edgecolor="0.8", linewidth=0.1, alpha=0.5)
        z = zeros.position
        ax.scatter(z[:, 0], z[:, 1], z[:, 2], s=120, facecolors="none", edgecolors="blue",
                   linewidths=2, label="zeros (find)")
        if len(nz):
            w = mesh.V[nz]
            ax.scatter(w[:, 0], w[:, 1], w[:, 2], s=60, marker="D", c="limegreen",
                       label="winding (contour)")
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_title(f"sphere: {len(zeros)} zeros, index sum {zeros.index.sum():+.2f}")
        if k == 0:
            ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    fig.savefig(OUT / "winding_sphere.png", dpi=90)
    print("saved", OUT / "winding_sphere.png")


if __name__ == "__main__":
    run_planar()
    run_sphere()
