"""Cross field on the unit sphere (paper, section 6.1): expect 8 singularities (anticube)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crossfield import TriMesh, solve_cross_field, find_singularities
from crossfield.geometry import icosphere

level = int(sys.argv[1]) if len(sys.argv) > 1 else 3
eps = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15

V, F = icosphere(level)
mesh = TriMesh.from_arrays(V, F)
print(f"triangles={len(F)}, h={mesh.h:.3f}, eps={eps}, chi={mesh.euler_characteristic}")
res = solve_cross_field(mesh, eps=eps, verbose=False)
sing = find_singularities(res)
P = sing.position / np.linalg.norm(sing.position, axis=1)[:, None]
print(f"singularities: {len(sing)}, index sum = {sing.index.sum():+.2f} (chi = {mesh.euler_characteristic})")
D = np.linalg.norm(P[:, None] - P[None], axis=2) + 9 * np.eye(len(P))
print("nearest-neighbour distances:", np.round(D.min(axis=1), 3))
print(np.round(P, 3))
