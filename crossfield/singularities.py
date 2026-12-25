"""Singularities (zeros) of the Crouzeix-Raviart cross field and per-triangle crosses."""
from dataclasses import dataclass
import numpy as np


def triangle_nodal(result):
    """(m,3,2) nodal cross vectors of every triangle, in the frame of its local edge 0."""
    return result.fem.local_nodal(result.x)


def triangle_cross_vectors(result):
    """Per-triangle cross at the centroid: (PD1, PD2, norm) with PD1, PD2 unit 3D vectors.

    PD2 = n x PD1. Directions in the plane of the triangle, measured from its local edge 0.
    """
    mesh = result.mesh if hasattr(result, "mesh") else result.fem.mesh
    Fn = triangle_nodal(result)
    Fc = Fn.mean(axis=1)                            # w_i(centroid) = 1/3
    theta = np.arctan2(Fc[:, 1], Fc[:, 0]) / 4.0
    d0 = mesh.V[mesh.EV[mesh.FE[:, 0], 1]] - mesh.V[mesh.EV[mesh.FE[:, 0], 0]]
    d0 /= np.linalg.norm(d0, axis=1)[:, None]
    t0 = np.cross(mesh.normal, d0)
    pd1 = np.cos(theta)[:, None] * d0 + np.sin(theta)[:, None] * t0
    pd2 = np.cross(mesh.normal, pd1)
    return pd1, pd2, np.linalg.norm(Fc, axis=1)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _is_flat(mesh, tol=1e-9):
    return bool(np.abs(mesh.normal - mesh.normal[0]).max() < tol)


def vertex_winding_indices(result):
    """Index of every vertex cell from the contour integral (1/(2 pi)) \u222e d(4 theta) / 4.

    The barycentric dual cell of a vertex v is bounded by the midpoints of the edges at v and
    the centroids of the triangles at v; the cells partition the domain. In every triangle the
    contour is  midpoint(edge a) -> centroid -> midpoint(edge b)  (counter-clockwise around v).
    The field is affine on each of these two segments, so the angle swept by its image is exactly
    the wrapped difference of the end angles (a straight segment that avoids the origin sweeps
    less than pi): there is no aliasing. F at an edge midpoint is the edge unknown, F at the
    centroid is (F_0 + F_1 + F_2)/3.

    Interior vertex:  index = sum of the sweeps / (8 pi)  (+ (2 pi - beta)/(2 pi) on curved
    surfaces, the holonomy of the angle defect; beta = sum of the triangle angles at v).
    The loop is closed and F is continuous along it, so 4*index is an integer.

    Boundary vertex (flat meshes only): the loop is open, from the midpoint of one boundary edge
    to the midpoint of the other. It is closed along the boundary, where the cross is aligned
    with the edges, i.e. by the minimal rotation wrap(-4 beta). On curved meshes the boundary
    cell is not analysed (NaN).

    Returns (index, boundary): index (n,), boundary flag (n,).
    """

    mesh = result.fem.mesh
    Fn = triangle_nodal(result)                      # (m,3,2), local edge i opposite vertex i
    Fc = Fn.mean(axis=1)
    ang = np.arctan2(Fn[:, :, 1], Fn[:, :, 0])
    angc = np.arctan2(Fc[:, 1], Fc[:, 0])
    V, F = mesh.V, mesh.F
    sweep = np.zeros((len(F), 3))
    corner = np.zeros((len(F), 3))
    for k in range(3):
        a, b = (k + 2) % 3, (k + 1) % 3
        sweep[:, k] = _wrap(angc - ang[:, a]) + _wrap(ang[:, b] - angc)
        u, w = V[F[:, (k + 1) % 3]] - V[F[:, k]], V[F[:, (k + 2) % 3]] - V[F[:, k]]
        cosv = np.einsum("ij,ij->i", u, w) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1))
        corner[:, k] = np.arccos(np.clip(cosv, -1, 1))
    theta = np.bincount(F.ravel(), weights=sweep.ravel(), minlength=len(V))
    beta = np.bincount(F.ravel(), weights=corner.ravel(), minlength=len(V))
    boundary = np.zeros(len(V), dtype=bool)
    boundary[mesh.EV[mesh.boundary_edge].ravel()] = True

    index = np.full(len(V), np.nan)
    inner = ~boundary
    index[inner] = theta[inner] / (8 * np.pi) + (2 * np.pi - beta[inner]) / (2 * np.pi)
    if _is_flat(mesh):
        index[boundary] = (theta[boundary] + _wrap(-4 * beta[boundary])) / (8 * np.pi)
    return index, boundary


@dataclass
class Singularities:
    """Singularities located by cells: vertex v with a non-zero contour index owns the zero.

    vertex     vertex id whose dual cell contains the zero
    triangle   triangle of the star of that vertex where |F| (at the centroid) is smallest
    position   centroid of that triangle (a representative point; the precise position inside
               the cell is not determined)
    index      (k,) in cross units (+-1/4, +-1/2, ...)
    suspicious vertices where 4*index is clearly not an integer (|frac| > 0.1): the contour
               passes (almost) through a zero or the cell was not analysed; the count may be off
    """
    vertex: np.ndarray
    triangle: np.ndarray
    position: np.ndarray
    index: np.ndarray
    suspicious: np.ndarray

    def __len__(self):
        return len(self.index)


def find_singularities(result, threshold=0.125):
    """Singularities from the contour indices of the vertex cells (|index| > threshold)."""
    mesh = result.fem.mesh
    idx, _ = vertex_winding_indices(result)
    q = 4 * np.nan_to_num(idx)
    frac = np.abs(q - np.round(q))
    suspicious = np.where(frac > 0.1)[0]
    sel = np.where(np.abs(np.nan_to_num(idx)) > threshold)[0]
    Fn = triangle_nodal(result)
    cnorm = np.linalg.norm(Fn.mean(axis=1), axis=1)
    cent = mesh.triangle_centroids()
    tri = np.zeros(len(sel), dtype=np.int64)
    for j, v in enumerate(sel):
        star = np.where((mesh.F == v).any(axis=1))[0]
        tri[j] = star[np.argmin(cnorm[star])]
    return Singularities(sel, tri, cent[tri] if len(sel) else np.zeros((0, 3)),
                         np.round(4 * idx[sel]) / 4, suspicious)


@dataclass
class AllSingularities:
    """Interior zeros + boundary corners of one cross field, with the Poincare-Hopf check.

    interior      singularities of the vertex cells (including cells at the boundary)
    corner_ids    boundary vertices with non-zero effective corner index
    corner_index  their index  t/(2 pi) - wrap(4 t)/(8 pi)  (see mesh.boundary_corner_indices)
    total         interior index sum + corner index sum, should equal chi (flat meshes)
    residual      total - chi
    """
    interior: Singularities
    corner_ids: np.ndarray
    corner_index: np.ndarray
    total: float
    chi: int
    residual: float


def all_singularities(result, threshold=0.125):
    from .mesh import boundary_corner_indices

    mesh = result.fem.mesh
    interior = find_singularities(result, threshold=threshold)
    cid, cidx = boundary_corner_indices(mesh)
    total = float(interior.index.sum() + cidx.sum())
    chi = mesh.euler_characteristic
    return AllSingularities(interior, cid, cidx, total, chi, total - chi)
