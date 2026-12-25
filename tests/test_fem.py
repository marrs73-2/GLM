import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crossfield import TriMesh, CrossFieldFEM, triangulate_polygon, circle_loop, load_mesh
from crossfield.solver import free_mask

DATA = Path("/home/marrs73/MEPHI/NumMethods/external_repos/libigl-tutorial-data/libigl-tutorial-data")


def planar_mesh():
    V, F = triangulate_polygon(circle_loop(radius=1.0, n=40), h=0.25)
    return TriMesh.from_arrays(V, F)


def curved_mesh():
    V, F = triangulate_polygon(circle_loop(radius=1.0, n=40), h=0.25)
    V = V.copy()
    V[:, 2] = 0.3 * np.sin(2 * V[:, 0]) * np.cos(1.5 * V[:, 1]) + 0.2 * V[:, 0] * V[:, 1]
    return TriMesh.from_arrays(V, F)


def test_jacobian_and_gradient_fd():
    for mesh in (planar_mesh(), curved_mesh()):
        fem = CrossFieldFEM(mesh)
        rng = np.random.default_rng(0)
        x = rng.normal(size=fem.n_dof)
        eps = 0.3
        r, J = fem.residual_jacobian(x, eps)
        v = rng.normal(size=fem.n_dof)
        h = 1e-6
        r_fd = (fem.energy(x + h * v, eps) - fem.energy(x - h * v, eps)) / (2 * h)
        assert abs(r_fd - r @ v) < 1e-6 * max(1, abs(r_fd)), (r_fd, r @ v)
        J_fd = (fem.residual_jacobian(x + h * v, eps, False) - fem.residual_jacobian(x - h * v, eps, False)) / (2 * h)
        err = np.abs(J_fd - J @ v).max()
        assert err < 1e-5 * max(1, np.abs(J_fd).max()), err


def test_cr_matrices_vs_libigl():
    import igl
    mesh = curved_mesh()
    fem = CrossFieldFEM(mesh, alpha=np.zeros_like(mesh.alpha))
    K = fem.stiffness()
    const = np.zeros(fem.n_dof)
    const[0::2] = 1.0
    assert np.abs(K @ const).max() < 1e-10          # constants are in the kernel
    assert abs(fem.mass_diag()[0::2].sum() - mesh.area.sum()) < 1e-12 * mesh.area.sum() * 10
    _, uE, EMAP = igl.unique_edge_map(mesh.F)[:3]
    Kigl = igl.crouzeix_raviart_cotmatrix(mesh.V, mesh.F, uE, EMAP)
    Migl = igl.crouzeix_raviart_massmatrix(mesh.V, mesh.F, uE, EMAP)
    # map igl edges -> our edges
    key = lambda e: tuple(sorted(e))
    ours = {key(e): i for i, e in enumerate(mesh.EV)}
    perm = np.array([ours[key(e)] for e in uE])
    K0 = fem.stiffness()[0::2, 0::2]          # alpha = 0: scalar block on f1 comps
    Kp = K0[perm][:, perm]
    diff = abs(Kp - Kigl).max()
    ratio = (Kigl.diagonal() / Kp.diagonal())
    print("stiffness max diff:", diff, " igl/ours diag ratio:", ratio.min(), ratio.max())
    mratio = Migl.diagonal() / fem.mass_diag()[0::2][perm]
    print("mass ratio igl/ours:", mratio.min(), mratio.max())
    assert diff < 1e-9 or (ratio.max() - ratio.min()) < 1e-9


def test_planar_rotation_consistency():
    """Edge-frame energy == global-frame energy for the same planar field."""
    mesh = planar_mesh()
    fem_e = CrossFieldFEM(mesh)
    fem_g = CrossFieldFEM(mesh, alpha=np.zeros_like(mesh.alpha))
    rng = np.random.default_rng(1)
    phi = np.arctan2(*(mesh.V[mesh.EV[:, 1], :2] - mesh.V[mesh.EV[:, 0], :2]).T[::-1])
    xg = rng.normal(size=fem_g.n_dof)
    # edge-frame values: f_edge = Rot(-4 phi) f_global
    c, s = np.cos(4 * phi), np.sin(4 * phi)
    g = xg.reshape(-1, 2)
    xe = np.stack([c * g[:, 0] + s * g[:, 1], -s * g[:, 0] + c * g[:, 1]], axis=1).reshape(-1)
    e1, e2 = fem_e.energy(xe, 0.4), fem_g.energy(xg, 0.4)
    assert abs(e1 - e2) < 1e-10 * abs(e2), (e1, e2)


def test_hard_edges_cube():
    V, F = load_mesh(DATA / "cube.obj")
    mesh = TriMesh.from_arrays(V, F, hard_angle_deg=30)
    assert mesh.hard_edge.sum() == 12, mesh.hard_edge.sum()
    assert mesh.euler_characteristic == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
