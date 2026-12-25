"""Cross fields on planar domains: disk, square, L-shape, annulus."""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crossfield import (TriMesh, solve_cross_field, all_singularities, triangulate_polygon,
                        circle_loop, rectangle_loop)
from crossfield.viz import plot_planar

H = 0.08

domains = {
    "disk": (circle_loop(radius=1.0, n=80), []),
    "square": (rectangle_loop(0, 0, 2, 2), []),
    "L-shape": (np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], float), []),
    "annulus": (circle_loop(radius=1.0, n=80), [circle_loop(radius=0.4, n=32)]),
}

fig, axes = plt.subplots(2, 2, figsize=(13, 13))
for ax, (name, (outer, holes)) in zip(axes.ravel(), domains.items()):
    V, F = triangulate_polygon(outer, holes, h=H)
    mesh = TriMesh.from_arrays(V, F)
    res = solve_cross_field(mesh, eps=2 * mesh.h, verbose=False)
    allsing = all_singularities(res)
    sing = allsing.interior
    print(f"{name:8s}: triangles={len(F)}, edges={mesh.n_edges}, chi={mesh.euler_characteristic}")
    print(f"   interior singularities: {len(sing)}, indices sum = {sing.index.sum():+.2f}")
    for p, i in zip(sing.position, sing.index):
        print(f"      ({p[0]:+.3f}, {p[1]:+.3f})  index {i:+.4f}")
    print(f"   boundary corners: {len(allsing.corner_ids)}, exact indices sum = "
          f"{allsing.corner_index.sum():+.6f}")
    print(f"   Poincare-Hopf: total = {allsing.total:+.6f}, chi = {allsing.chi}, "
          f"residual = {allsing.residual:+.2e}")
    last = res.history[-1]
    print(f"   final: E={last[2]:.6g}, |r|={last[3]:.2e}, Newton iterations={len(res.history)}")
    plot_planar(res, sing, ax=ax, title=f"{name}: {len(sing)} interior singularities")
plt.tight_layout()
out = Path(__file__).resolve().parent / "planar_demo.png"
plt.savefig(out, dpi=110)
print("saved", out)
