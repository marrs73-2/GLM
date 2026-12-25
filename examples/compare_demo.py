"""Compare cross fields: Ginzburg-Landau (ours) vs Laplacian smoothing vs Gmsh (guiding field),
with singularities also detected by libigl on every per-triangle field.

usage: python examples/compare_demo.py [case ...]     cases: disk square L annulus sphere
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crossfield import (solve_cross_field, find_singularities, triangle_cross_vectors,
                        boundary_corner_indices)
from crossfield import compare as C
from crossfield.viz import plot_planar_vectors

H = 0.1
L_SHAPE = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
CASES = {
    "disk": (C.gmsh_disk(1.0), H),
    "square": (C.gmsh_polygon([(0, 0), (2, 0), (2, 2), (0, 2)]), H),
    "L": (C.gmsh_polygon(L_SHAPE), H),
    "annulus": (C.gmsh_annulus(1.0, 0.4), H),
    "sphere": (C.gmsh_sphere(1.0), 0.15),
}


def deg(x):
    return np.degrees(x)


def run_case(name, build, h, ax_row=None):
    ref = C.gmsh_reference(build, h)
    mesh = ref.mesh
    print(f"\n=== {name}: {len(mesh.F)} triangles (from gmsh), mean edge {mesh.h:.3f}, "
          f"chi = {mesh.euler_characteristic}")

    gl = solve_cross_field(mesh, eps=2 * mesh.h)
    lap = C.laplace_result(mesh, gl.fem)
    fields = {
        "GL (ours)": triangle_cross_vectors(gl)[:2],
        "Laplace (4.2)": triangle_cross_vectors(lap)[:2],
        "Gmsh (heat eq.)": (ref.pd1, ref.pd2),
    }
    gl_sing = find_singularities(gl)
    native = {"GL (ours)": (gl_sing.position, gl_sing.index),
              "Gmsh (heat eq.)": (ref.sing_pos, ref.sing_index)}
    cid, cidx = boundary_corner_indices(mesh)
    print(f"  boundary corners: {len(cid)}, exact index sum = {cidx.sum():+.6f}")

    print(f"  {'method':16s} {'native sing':>12s} {'sum':>6s} | {'igl sing':>8s} {'sum':>6s} | "
          f"{'edge jump RMS':>13s} {'max':>6s} | {'bdry dev RMS':>12s}")
    igl_res = {}
    for label, (pd1, pd2) in fields.items():
        v, ind = C.igl_singularities(mesh, pd1, pd2)
        igl_res[label] = (mesh.V[v], ind)
        jump = deg(C.edge_mismatch_angles(mesh, pd1))
        bd = deg(C.boundary_alignment_angles(mesh, pd1))
        nat = native.get(label)
        nat_s = f"{len(nat[0]):12d} {nat[1].sum():+6.2f}" if nat else f"{'-':>12s} {'-':>6s}"
        bd_s = f"{np.sqrt((bd ** 2).mean()):12.2f}" if len(bd) else f"{'-':>12s}"
        print(f"  {label:16s} {nat_s} | {len(v):8d} {ind.sum():+6.2f} | "
              f"{np.sqrt((jump ** 2).mean()):11.2f} deg {np.abs(jump).max():6.1f} | {bd_s}")

    names = list(fields)
    print("  mean |angle difference| between per-triangle crosses (deg):")
    for i in range(3):
        for j in range(i + 1, 3):
            d = deg(np.abs(C.directional_difference(mesh, fields[names[i]][0], fields[names[j]][0])))
            print(f"    {names[i]:16s} vs {names[j]:16s}: mean {d.mean():5.1f}, median {np.median(d):5.1f}, "
                  f"<10deg: {(d < 10).mean() * 100:4.0f}%")
    bverts = np.unique(mesh.EV[mesh.boundary_edge].ravel())
    for label, (pos, _) in native.items():
        if len(pos) == 0:
            continue
        line = f"  {label:16s} singularities: "
        if len(pos) > 1:
            D = np.linalg.norm(pos[:, None] - pos[None], axis=2) + 9 * np.eye(len(pos))
            line += f"min pairwise distance {D.min():.3f}; "
        if len(bverts):
            db = np.linalg.norm(pos[:, None] - mesh.V[bverts][None], axis=2).min(axis=1)
            line += f"distance to boundary mean {db.mean():.3f} (min {db.min():.3f})"
        if name == "sphere" and len(pos) > 1:
            P = pos / np.linalg.norm(pos, axis=1)[:, None]
            D = np.linalg.norm(P[:, None] - P[None], axis=2)
            iu = np.triu_indices(len(P), 1)
            line += (f"; log-energy -sum_(i!=j) log|xi-xj| = {-2 * np.log(D[iu]).sum():.4f}"
                     f", sorted nearest-neighbour distances {np.round(np.sort((D + 9 * np.eye(len(P))).min(1)), 3)}")
        print(line)
    dist = C.match_points(gl_sing.position, ref.sing_pos)
    if dist is not None and len(gl_sing) == len(ref.sing_pos):
        print(f"  GL vs gmsh singularities, matched distances: mean {dist.mean():.3f}, max {dist.max():.3f}"
              f"  (domain size ~ {np.ptp(mesh.V, axis=0).max():.2f}, h = {mesh.h:.3f})")
    else:
        print(f"  singularity counts differ: GL {len(gl_sing)}, gmsh {len(ref.sing_pos)}")

    if ax_row is not None:
        for ax, label in zip(ax_row, names):
            pd1, pd2 = fields[label]
            markers = {"igl": igl_res[label]}
            if label in native:
                markers = {"native": native[label], "igl": igl_res[label]}
            plot_planar_vectors(mesh, pd1, pd2, None, markers, ax, 0.45, f"{name}: {label}")


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["disk", "square", "L", "annulus"]
    planar = [w for w in wanted if w != "sphere"]
    fig, axes = (plt.subplots(len(planar), 3, figsize=(18, 6 * len(planar)), squeeze=False)
                 if planar else (None, None))
    k = 0
    for w in wanted:
        build, h = CASES[w]
        if w == "sphere":
            run_case(w, build, h)
        else:
            run_case(w, build, h, axes[k])
            k += 1
    if fig is not None:
        plt.tight_layout()
        out = Path(__file__).resolve().parent / "compare_demo.png"
        plt.savefig(out, dpi=80)
        print("\nsaved", out)
