"""Comparison of cross fields: Ginzburg-Landau (this package), Laplacian smoothing,
and the reference field produced by Gmsh (Mesh.Algorithm = 11).

Notes on Gmsh 4.15: ``gmsh.model.mesh.computeCrossField()`` crashes on the installed build
(PETSc error in its quad-layout stage), and it is not Ginzburg-Landau any more. We use the
cross field that the quasi-structured quad algorithm builds internally (heat-equation
diffusion of the 4*theta vector + renormalisation). It is exposed as the view "guiding_field":
per-triangle directions ("VT") and singularities ("VP"). The triangles of that view are taken
as the common mesh for all methods.
"""
from dataclasses import dataclass

import numpy as np

from .mesh import TriMesh
from .solver import CrossFieldResult, laplace_init
from .fem import CrossFieldFEM
from .singularities import triangle_cross_vectors

GMSH_INT_SCALING = 1e-8


# ----------------------------------------------------------------- gmsh side
@dataclass
class GmshReference:
    mesh: TriMesh
    pd1: np.ndarray          # (m,3) unit direction of one branch of the cross, per triangle
    pd2: np.ndarray          # (m,3) n x pd1
    sing_pos: np.ndarray     # (k,3)
    sing_index: np.ndarray   # (k,) in cross units (+-1/4)


def _gmsh_raw(build, h):
    import gmsh
    gmsh.initialize(["-nopopup"])
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("reference")
        build(gmsh)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.Algorithm", 11)
        gmsh.model.mesh.generate(2)
        views = gmsh.view.getTags()
        if len(views) == 0:
            raise RuntimeError("gmsh produced no guiding_field view")
        types, _, data = gmsh.view.getListData(views[0])
        out = {t: np.array(d) for t, d in zip(types, data)}
    finally:
        gmsh.finalize()
    return out


def _gmsh_worker(conn, build, h):
    try:
        conn.send(("ok", _gmsh_raw(build, h)))
    except BaseException as e:      # noqa: BLE001 - forward everything to the parent
        conn.send(("error", repr(e)))
    conn.close()


def gmsh_reference(build, h, hard_angle_deg=None):
    """build(gmsh): callable creating (and synchronising) the geometry with gmsh.model.occ.

    The geometry is meshed with size h and Mesh.Algorithm = 11; the guiding field is read back.
    Gmsh runs in a forked child process: repeated initialisation in one process does not
    recreate the guiding field, and this also isolates possible crashes.
    """
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_gmsh_worker, args=(child, build, h))
    proc.start()
    child.close()
    try:
        status, payload = parent.recv()
    except EOFError:
        proc.join()
        raise RuntimeError("gmsh process crashed (exit code %s)" % proc.exitcode)
    proc.join()
    if status != "ok":
        raise RuntimeError(f"gmsh failed: {payload}")
    data = payload

    vt = data["VT"].reshape(-1, 18)
    m = len(vt)
    # list format: x1 x2 x3 y1 y2 y3 z1 z2 z3, then the 3 vectors of the 3 nodes
    P = np.stack([vt[:, 0:3], vt[:, 3:6], vt[:, 6:9]], axis=2)                      # (m,3,3)
    pts = P.reshape(-1, 3)
    key = np.round(pts / (1e-3 * h)).astype(np.int64)    # view data are float32: merge with tolerance
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V, F = pts[first], inv.reshape(-1, 3)
    mesh = TriMesh.from_arrays(V, F, hard_angle_deg=hard_angle_deg)

    vec = vt[:, 9:].reshape(m, 3, 3)                       # direction * size at the 3 corners
    vec = vec / np.linalg.norm(vec, axis=2, keepdims=True)
    pd1 = _average_cross_direction(vec, mesh.normal)
    pd2 = np.cross(mesh.normal, pd1)

    if "VP" in data:
        vp = data["VP"].reshape(-1, 6)
        pos = vp[:, :3]
        idx = np.round(vp[:, 4] / GMSH_INT_SCALING) / 4.0
    else:
        pos, idx = np.zeros((0, 3)), np.zeros(0)
    return GmshReference(mesh, pd1, pd2, pos, idx)


def _average_cross_direction(vec, normal):
    """Average the three corner directions modulo 90 degrees (average of exp(4 i theta))."""
    t = vec - np.einsum("mkj,mj->mk", vec, normal)[:, :, None] * normal[:, None, :]
    t /= np.linalg.norm(t, axis=2, keepdims=True)
    ref = t[:, 0]
    perp = np.cross(normal, ref)
    ang = np.arctan2(np.einsum("mkj,mj->mk", t, perp), np.einsum("mkj,mj->mk", t, ref))
    z = np.exp(4j * ang).mean(axis=1)
    th = np.angle(z) / 4.0
    d = np.cos(th)[:, None] * ref + np.sin(th)[:, None] * perp
    return d / np.linalg.norm(d, axis=1)[:, None]


# ---- geometry builders for gmsh (occ) ----
def gmsh_disk(radius=1.0):
    def build(g):
        g.model.occ.addDisk(0, 0, 0, radius, radius)
        g.model.occ.synchronize()
    return build


def gmsh_annulus(r_out=1.0, r_in=0.4):
    def build(g):
        a = g.model.occ.addDisk(0, 0, 0, r_out, r_out)
        b = g.model.occ.addDisk(0, 0, 0, r_in, r_in)
        g.model.occ.cut([(2, a)], [(2, b)])
        g.model.occ.synchronize()
    return build


def gmsh_polygon(points):
    def build(g):
        pts = [g.model.occ.addPoint(x, y, 0) for x, y in points]
        k = len(pts)
        lines = [g.model.occ.addLine(pts[i], pts[(i + 1) % k]) for i in range(k)]
        loop = g.model.occ.addCurveLoop(lines)
        g.model.occ.addPlaneSurface([loop])
        g.model.occ.synchronize()
    return build


def gmsh_sphere(radius=1.0):
    def build(g):
        g.model.occ.addSphere(0, 0, 0, radius)
        g.model.occ.synchronize()
    return build


def gmsh_step(path):
    def build(g):
        g.merge(str(path))
        g.model.occ.synchronize() if hasattr(g.model.occ, "synchronize") else None
    return build


# ------------------------------------------------------------ other methods
def laplace_result(mesh, fem=None):
    """Section 4.2: Laplacian smoothing + projection back onto the unit circle."""
    fem = fem or CrossFieldFEM(mesh)
    return CrossFieldResult(laplace_init(fem), float("nan"), fem, [])


def igl_singularities(mesh, pd1, pd2):
    """Vertex singularities of a per-triangle cross field with libigl.

    Returns (vertex_ids, index) with index in cross units (+1/4, -1/4, ...). Boundary vertices
    are not analysed by libigl.
    """
    import igl
    c1, c2 = igl.comb_cross_field(mesh.V, mesh.F, pd1, pd2)
    mismatch = igl.cross_field_mismatch(mesh.V, mesh.F, c1, c2, True)
    is_sing, index = igl.find_cross_field_singularities(mesh.V, mesh.F, mismatch)
    verts = np.where(np.asarray(is_sing) != 0)[0]
    ind = np.asarray(index)[verts]
    ind = np.where(ind > 2, ind - 4, ind) / 4.0        # 3 -> -1/4
    return verts, ind


# ------------------------------------------------------------------ metrics
def _wrap_quarter(angle):
    """Wrap an angle to (-pi/4, pi/4] (cross symmetry)."""
    return np.arctan2(np.sin(4 * angle), np.cos(4 * angle)) / 4.0


def directional_difference(mesh, pd1_a, pd1_b):
    """Per-triangle angle between two crosses, in (-pi/4, pi/4]."""
    n = mesh.normal
    sin = np.einsum("mj,mj->m", n, np.cross(pd1_a, pd1_b))
    cos = np.einsum("mj,mj->m", pd1_a, pd1_b)
    return _wrap_quarter(np.arctan2(sin, cos))


def edge_mismatch_angles(mesh, pd1):
    """Angle jump of the cross across every interior edge (after unfolding the two
    triangles around the shared edge), in (-pi/4, pi/4]."""
    inner = np.where(~mesh.boundary_edge)[0]
    f1, f2 = mesh.EF[inner, 0], mesh.EF[inner, 1]
    e = mesh.V[mesh.EV[inner, 1]] - mesh.V[mesh.EV[inner, 0]]
    e /= np.linalg.norm(e, axis=1)[:, None]
    n1, n2 = mesh.normal[f1], mesh.normal[f2]
    psi = np.arctan2(np.einsum("ej,ej->e", e, np.cross(n1, n2)), np.einsum("ej,ej->e", n1, n2))
    v = pd1[f1]
    c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]
    vr = v * c + np.cross(e, v) * s + e * np.einsum("ej,ej->e", e, v)[:, None] * (1 - c)
    w = pd1[f2]
    phi = np.arctan2(np.einsum("ej,ej->e", n2, np.cross(vr, w)), np.einsum("ej,ej->e", vr, w))
    return _wrap_quarter(phi)


def boundary_alignment_angles(mesh, pd1):
    """Deviation (rad, in (-pi/4, pi/4]) of the cross from the tangent of each boundary/hard
    edge, evaluated in the adjacent triangle."""
    ed = np.where(mesh.fixed_edge & ~mesh.pinned_edge)[0]
    if len(ed) == 0:
        return np.zeros(0)
    t = mesh.EF[ed, 0]
    e = mesh.V[mesh.EV[ed, 1]] - mesh.V[mesh.EV[ed, 0]]
    e /= np.linalg.norm(e, axis=1)[:, None]
    n = mesh.normal[t]
    sin = np.einsum("ej,ej->e", n, np.cross(e, pd1[t]))
    cos = np.einsum("ej,ej->e", e, pd1[t])
    return _wrap_quarter(np.arctan2(sin, cos))


def match_points(p, q):
    """Optimal one-to-one matching distance statistics between two point sets."""
    from scipy.optimize import linear_sum_assignment
    if len(p) == 0 or len(q) == 0:
        return None
    D = np.linalg.norm(p[:, None] - q[None], axis=2)
    r, c = linear_sum_assignment(D)
    return D[r, c]
