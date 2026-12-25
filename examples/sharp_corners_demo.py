"""Poincare-Hopf check on domains with sharp corners (contour-based singularities).

For each domain we report the vertex-cell zeros, the effective corner indices, the total (which
should equal chi) and the number of suspicious vertices (4*index not close to an integer).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crossfield import TriMesh, solve_cross_field, all_singularities, triangulate_polygon


def wedge(angle_deg, length=1.0):
    a = np.deg2rad(angle_deg)
    return np.array([[0.0, 0.0], [length, 0.0], [length * np.cos(a), length * np.sin(a)]])


CASES = {
    "triangle 18/72/90": (np.array([[0, 0], [1, 0], [0.9, 0.3]]), 0.05),
    "wedge 8 deg": (wedge(8.0, 1.0), 0.04),
    "wedge 8 deg, coarse": (wedge(8.0, 1.0), 0.08),
}

for name, (outer, h) in CASES.items():
    V, F = triangulate_polygon(outer, h=h, min_angle=20.0)
    mesh = TriMesh.from_arrays(V, F)
    res = solve_cross_field(mesh, eps=2 * mesh.h)
    s = all_singularities(res)
    print(f"{name}: triangles={len(F)}, chi={s.chi}, zeros={len(s.interior)} "
          f"(sum {s.interior.index.sum():+.2f}), corners={len(s.corner_ids)} "
          f"(sum {s.corner_index.sum():+.4f}), total={s.total:+.4f}, residual={s.residual:+.2e}, "
          f"suspicious={len(s.interior.suspicious)}")
