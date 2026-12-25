"""Triangle mesh with the edge-based data needed for Crouzeix-Raviart cross fields.

Conventions
-----------
* Local edge ``i`` of a triangle is the edge *opposite* local vertex ``i``.
* Every global edge ``p`` has the frame direction ``e^p = V[j] - V[i]`` with
  ``i < j``; the cross angle on the edge is measured from ``e^p`` in the
  (consistently oriented) plane of the adjacent triangles.
* ``alpha[t, i]`` is the signed angle (in the plane of triangle ``t``) from the
  direction of its local edge 0 to the direction of its local edge ``i``.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def orient_faces(F):
    """Make triangle orientations consistent (per connected component)."""
    F = np.array(F, dtype=np.int64)
    m = len(F)
    n = F.max() + 1
    he = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2)
    face_of = np.repeat(np.arange(m), 3)
    key = np.minimum(he[:, 0], he[:, 1]) * n + np.maximum(he[:, 0], he[:, 1])
    order = np.argsort(key, kind="stable")
    ks = key[order]
    same_next = ks[1:] == ks[:-1]
    if np.any(same_next[1:] & same_next[:-1]):
        raise ValueError("non-manifold edge: more than two triangles share an edge")
    i1 = order[:-1][same_next]
    i2 = order[1:][same_next]
    parity = (np.all(he[i1] == he[i2], axis=1)).astype(np.int8)
    adj = [[] for _ in range(m)]
    for a, b, p in zip(face_of[i1], face_of[i2], parity):
        adj[a].append((b, p))
        adj[b].append((a, p))
    flip = -np.ones(m, dtype=np.int8)
    for s in range(m):
        if flip[s] >= 0:
            continue
        flip[s] = 0
        queue = deque([s])
        while queue:
            a = queue.popleft()
            for b, p in adj[a]:
                want = flip[a] ^ p
                if flip[b] < 0:
                    flip[b] = want
                    queue.append(b)
                elif flip[b] != want:
                    raise ValueError("surface is not orientable")
    F[flip == 1] = F[flip == 1][:, [0, 2, 1]]
    return F


@dataclass
class TriMesh:
    V: np.ndarray            # (n,3)
    F: np.ndarray            # (m,3)
    EV: np.ndarray           # (E,2) vertex ids, EV[:,0] < EV[:,1]
    FE: np.ndarray           # (m,3) FE[t,i] = edge opposite local vertex i
    EF: np.ndarray           # (E,2) adjacent triangles, -1 if boundary
    area: np.ndarray         # (m,)
    normal: np.ndarray       # (m,3) unit normals
    alpha: np.ndarray        # (m,3) frame angles, alpha[:,0] = 0
    boundary_edge: np.ndarray  # (E,) bool
    hard_edge: np.ndarray    # (E,) bool (sharp feature, interior edge)
    fixed_edge: np.ndarray   # (E,) bool: boundary | hard | pins
    pinned_edge: np.ndarray  # (E,) bool: pins of components without constraints
    h: float                 # mean edge length

    @property
    def n_edges(self):
        return len(self.EV)

    @property
    def euler_characteristic(self):
        return len(self.V) - self.n_edges + len(self.F)

    def edge_midpoints(self):
        return 0.5 * (self.V[self.EV[:, 0]] + self.V[self.EV[:, 1]])

    def triangle_centroids(self):
        return self.V[self.F].mean(axis=1)

    @classmethod
    def from_arrays(cls, V, F, hard_angle_deg=None, orient=True):
        """Build the mesh data.

        hard_angle_deg: interior edges whose dihedral deviation (angle between
        the adjacent normals) exceeds this value are treated as hard edges
        (the cross is aligned with them, like with the boundary).
        """
        V = np.asarray(V, dtype=np.float64)
        if V.shape[1] == 2:
            V = np.hstack([V, np.zeros((len(V), 1))])
        F = np.asarray(F, dtype=np.int64)
        if orient:
            F = orient_faces(F)
        m, n = len(F), len(V)

        E3 = np.stack([F[:, [1, 2]], F[:, [2, 0]], F[:, [0, 1]]], axis=1)
        E3 = np.sort(E3, axis=2).reshape(-1, 2)
        key = E3[:, 0] * n + E3[:, 1]
        ukey, inv = np.unique(key, return_inverse=True)
        inv = inv.reshape(-1)
        EV = np.stack([ukey // n, ukey % n], axis=1)
        FE = inv.reshape(m, 3)
        E = len(EV)

        EF = -np.ones((E, 2), dtype=np.int64)
        face_ids = np.repeat(np.arange(m), 3)
        order = np.argsort(inv, kind="stable")
        e_sorted, f_sorted = inv[order], face_ids[order]
        first = np.r_[True, e_sorted[1:] != e_sorted[:-1]]
        EF[e_sorted[first], 0] = f_sorted[first]
        EF[e_sorted[~first], 1] = f_sorted[~first]
        boundary = EF[:, 1] < 0

        P = V[F]
        cr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        dbl = np.linalg.norm(cr, axis=1)
        if np.any(dbl < 1e-14):
            raise ValueError("degenerate triangles present")
        normal = cr / dbl[:, None]
        area = 0.5 * dbl

        d = V[EV[FE, 1]] - V[EV[FE, 0]]            # (m,3,3) edge directions
        d0 = d[:, 0:1, :]
        sin_a = np.einsum("mk,mik->mi", normal, np.cross(d0, d))
        cos_a = np.einsum("mik,mik->mi", np.broadcast_to(d0, d.shape), d)
        alpha = np.arctan2(sin_a, cos_a)

        hard = np.zeros(E, dtype=bool)
        if hard_angle_deg is not None:
            inner = ~boundary
            cosang = np.einsum("ek,ek->e", normal[EF[inner, 0]], normal[EF[inner, 1]])
            hard[np.where(inner)[0]] = cosang < np.cos(np.deg2rad(hard_angle_deg))

        fixed = boundary | hard

        # every connected component needs at least one constrained edge
        rows = EF[~boundary, 0]
        cols = EF[~boundary, 1]
        A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, m))
        ncomp, label = connected_components(A, directed=False)
        pinned = np.zeros(E, dtype=bool)
        edge_comp = label[EF[:, 0]]
        for c in range(ncomp):
            idx = np.where(edge_comp == c)[0]
            if not fixed[idx].any():
                pinned[idx[0]] = True
        fixed = fixed | pinned

        lens = np.linalg.norm(V[EV[:, 1]] - V[EV[:, 0]], axis=1)
        return cls(V, F, EV, FE, EF, area, normal, alpha, boundary, hard, fixed,
                   pinned, float(lens.mean()))


def interior_angle_sums(mesh):
    """Sum of the triangle angles at every vertex (beta), and a boundary-vertex flag."""
    V, F = mesh.V, mesh.F
    ang = np.zeros(len(V))
    for k in range(3):
        a, b, c = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        u, v = V[b] - V[a], V[c] - V[a]
        cosv = np.einsum("ij,ij->i", u, v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        np.add.at(ang, a, np.arccos(np.clip(cosv, -1, 1)))
    on_b = np.zeros(len(V), dtype=bool)
    on_b[mesh.EV[mesh.boundary_edge].ravel()] = True
    return ang, on_b


def boundary_corner_indices(mesh, tol=1e-9):
    """Effective index of boundary corners for a boundary-aligned cross field.

    With turning angle t = pi - beta (beta: interior angle), the boundary values of 4*theta jump
    at the vertex by 4t; the field fills the jump with the *minimal* rotation wrap(4t). The part
    of the geometric turning t/(2 pi) that is not absorbed by that rotation is the index carried
    by the corner:
        e = t / (2 pi) - wrap(4 t) / (8 pi)
    It is 0 for smooth boundary vertices (|4t| < pi), 1/4 for a right angle, -1/4 for a 270 deg
    reflex corner, and Poincare-Hopf reads  sum(interior zeros) + sum(e) = chi  (planar meshes).

    Returns (vertex_ids, e) for boundary vertices with |e| > tol.
    """
    beta, on_b = interior_angle_sums(mesh)
    t = np.pi - beta
    w = (4 * t + np.pi) % (2 * np.pi) - np.pi
    e = t / (2 * np.pi) - w / (8 * np.pi)
    ids = np.where(on_b & (np.abs(e) > tol))[0]
    return ids, e[ids]
