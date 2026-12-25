"""Domain definition and triangulation.

* planar domains (outer boundary + holes): ``triangulate_polygon`` (package ``triangle``)
* arbitrary surfaces: ``load_mesh`` (any format read by libigl: OBJ, OFF, STL, PLY, ...)
"""
import numpy as np


def circle_loop(center=(0.0, 0.0), radius=1.0, n=64):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([center[0] + radius * np.cos(t), center[1] + radius * np.sin(t)], axis=1)


def rectangle_loop(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def resample_loop(loop, h):
    """Subdivide every segment of a closed polygon into pieces of length <= h
    (the original corner vertices are kept)."""
    loop = np.asarray(loop, dtype=float)
    out = []
    for a, b in zip(loop, np.roll(loop, -1, axis=0)):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / h - 1e-9)))
        t = np.arange(k) / k
        out.append(a[None, :] + t[:, None] * (b - a)[None, :])
    return np.vstack(out)


def _interior_point(loop):
    import triangle as tr
    k = len(loop)
    seg = np.stack([np.arange(k), (np.arange(k) + 1) % k], axis=1)
    t = tr.triangulate({"vertices": loop, "segments": seg}, "p")
    return t["vertices"][t["triangles"][0]].mean(axis=0)


def triangulate_polygon(outer, holes=(), h=0.1, min_angle=30.0, hole_points=None):
    """Triangulate a planar domain with holes.

    outer, holes: closed polygons (k,2). Boundaries are resampled to edge length h and
    no Steiner points are added on them. Returns V (n,3) and F (m,3), CCW triangles.
    """
    import triangle as tr
    loops = [resample_loop(outer, h)] + [resample_loop(hl, h) for hl in holes]
    verts, segs, off = [], [], 0
    for lp in loops:
        k = len(lp)
        verts.append(lp)
        segs.append(np.stack([np.arange(k), (np.arange(k) + 1) % k], axis=1) + off)
        off += k
    pslg = {"vertices": np.vstack(verts), "segments": np.vstack(segs)}
    if len(holes):
        if hole_points is None:
            hole_points = [_interior_point(lp) for lp in loops[1:]]
        pslg["holes"] = np.asarray(hole_points, dtype=float)
    area = np.sqrt(3) / 4 * h * h
    t = tr.triangulate(pslg, f"pq{min_angle}a{area:.12g}Y")
    V = np.hstack([t["vertices"], np.zeros((len(t["vertices"]), 1))])
    return V, t["triangles"].astype(np.int64)


def icosphere(level=3, radius=1.0):
    """Unit-sphere triangulation by subdividing an icosahedron `level` times."""
    t = (1 + np.sqrt(5)) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                  (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
                  (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
                  (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)], dtype=np.int64)
    V = V / np.linalg.norm(V, axis=1)[:, None]
    for _ in range(level):
        cache, verts = {}, list(V)

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[k] = len(verts) - 1
            return cache[k]

        newF = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            newF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        V, F = np.array(verts), np.array(newF, dtype=np.int64)
    return radius * V, F


def load_mesh(path):
    import igl
    V, F = igl.read_triangle_mesh(str(path))
    return np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64)

import numpy as np
import gmsh


def get_tri_arrays(dim=2, tag=None, prune=True):
    """verts: (N,3) float64, tris: (M,3) int64 — индексы в verts."""
    gmsh.model.mesh.setOrder(1)          # иначе треугольники будут 6-узловыми
    gmsh.model.mesh.removeDuplicateNodes()

    # 1) вершины
    node_tags, coords, _ = gmsh.model.mesh.getNodes(
        dim=-1, tag=-1, includeBoundary=True, returnParametricCoord=False)
    node_tags = np.asarray(node_tags, dtype=np.int64)
    verts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)

    order = np.argsort(node_tags)        # чтобы маппить searchsorted'ом
    node_tags, verts = node_tags[order], verts[order]

    # 2) связность
    entities = [(dim, tag)] if tag is not None else gmsh.model.getEntities(dim)
    chunks = []
    for d, t in entities:
        etypes, _, enodes = gmsh.model.mesh.getElements(d, t)
        for et, en in zip(etypes, enodes):
            if et != 2:                  # берём только линейные треугольники
                continue
            en = np.asarray(en, dtype=np.int64).reshape(-1, 3)
            chunks.append(np.searchsorted(node_tags, en))

    tris = np.vstack(chunks) if chunks else np.empty((0, 3), np.int64)

    if prune:                            # выкинуть узлы, не занятые триангуляцией
        used, inv = np.unique(tris.ravel(), return_inverse=True)
        verts, tris = verts[used], inv.reshape(-1, 3)

    return verts, tris