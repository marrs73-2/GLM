"""Crouzeix-Raviart finite elements for the Ginzburg-Landau cross field.

Unknowns: ``x[2p], x[2p+1]`` = (cos 4 theta, sin 4 theta) of the cross on edge
``p``, measured in the frame of that edge.

In a triangle the three edge values are rotated into the frame of its local
edge 0 (rotation by ``4 alpha_i``) and interpolated with
``w_i = 1 - 2 lambda_i`` (lambda_i = barycentric coord of the opposite vertex).

Energy per triangle:
    1/2 int |grad F|^2 + 1/(4 eps^2) int (|F|^2 - 1)^2
"""
import numpy as np
import scipy.sparse as sp


def _quadrature():
    """Degree-4, 6-point rule on a triangle (weights sum to 1)."""
    a1, w1 = 0.445948490915965, 0.223381589678011
    a2, w2 = 0.091576213509771, 0.109951743655322
    lam = np.array([
        (a1, a1, 1 - 2 * a1), (a1, 1 - 2 * a1, a1), (1 - 2 * a1, a1, a1),
        (a2, a2, 1 - 2 * a2), (a2, 1 - 2 * a2, a2), (1 - 2 * a2, a2, a2),
    ])
    return lam, np.array([w1] * 3 + [w2] * 3)


class CrossFieldFEM:
    def __init__(self, mesh, alpha=None):
        """alpha: optional override of the frame angles (zeros => all edge
        components are expressed in one common frame; valid for planar tests)."""
        self.mesh = mesh
        m = len(mesh.F)
        self.m = m
        self.n_dof = 2 * mesh.n_edges
        self.A = mesh.area

        P = mesh.V[mesh.F]
        # grad lambda_i = n x (p_{i+2} - p_{i+1}) / (2A)
        opp = np.stack([P[:, 2] - P[:, 1], P[:, 0] - P[:, 2], P[:, 1] - P[:, 0]], axis=1)
        grad_lam = np.cross(mesh.normal[:, None, :], opp) / (2 * mesh.area)[:, None, None]
        # G_ij = A * grad w_i . grad w_j = 4 A grad lam_i . grad lam_j
        self.G = 4 * mesh.area[:, None, None] * np.einsum("mik,mjk->mij", grad_lam, grad_lam)

        lam, wq = _quadrature()
        self.wq = wq
        self.W = 1.0 - 2.0 * lam            # (q,3)

        self.dof = np.empty((m, 3, 2), dtype=np.int64)
        self.dof[:, :, 0] = 2 * mesh.FE
        self.dof[:, :, 1] = 2 * mesh.FE + 1
        self.dof = self.dof.reshape(m, 6)

        al = mesh.alpha if alpha is None else alpha
        c, s = np.cos(4 * al), np.sin(4 * al)
        Rb = np.zeros((m, 6, 6))
        for i in range(3):
            Rb[:, 2 * i, 2 * i] = c[:, i]
            Rb[:, 2 * i, 2 * i + 1] = -s[:, i]
            Rb[:, 2 * i + 1, 2 * i] = s[:, i]
            Rb[:, 2 * i + 1, 2 * i + 1] = c[:, i]
        self.Rb = Rb

        self._rows = np.repeat(self.dof[:, :, None], 6, axis=2).ravel()
        self._cols = np.repeat(self.dof[:, None, :], 6, axis=1).ravel()

    # ---------------------------------------------------------------- helpers
    def local_nodal(self, x):
        """(m,3,2): cross vectors of the three edges in the triangle frame."""
        g = x[self.dof]
        return np.einsum("mab,mb->ma", self.Rb, g).reshape(self.m, 3, 2)

    def _scatter_matrix(self, M):
        return sp.coo_matrix((M.ravel(), (self._rows, self._cols)),
                             shape=(self.n_dof, self.n_dof)).tocsr()

    def _scatter_vector(self, v):
        return np.bincount(self.dof.ravel(), weights=v.ravel(), minlength=self.n_dof)

    # -------------------------------------------------------------- operators
    def stiffness(self):
        """Linear part sum_T int grad w_m . grad w_n (acting on both comps)."""
        K = np.zeros((self.m, 6, 6))
        for c in range(2):
            K[:, c::2, c::2] = self.G
        Kg = np.einsum("mba,mbc,mcd->mad", self.Rb, K, self.Rb)
        return self._scatter_matrix(Kg)

    def mass_diag(self):
        """Exact CR mass matrix is diagonal: sum of A/3 over adjacent triangles."""
        v = np.repeat((self.A / 3.0)[:, None], 6, axis=1)
        return self._scatter_vector(v)

    # ----------------------------------------------------- energy / Newton data
    def energy(self, x, eps):
        Fn = self.local_nodal(x)
        grad_term = 0.5 * np.einsum("mij,mic,mjc->", self.G, Fn, Fn)
        Fq = np.einsum("qi,mic->mqc", self.W, Fn)
        s = (Fq ** 2).sum(-1) - 1.0
        pen = np.einsum("q,m,mq->", self.wq, self.A, s ** 2) / (4 * eps ** 2)
        return grad_term + pen

    def residual_jacobian(self, x, eps, jacobian=True):
        """Gradient of the energy (residual) and its Hessian (Newton matrix)."""
        Fn = self.local_nodal(x)
        Fq = np.einsum("qi,mic->mqc", self.W, Fn)
        s = (Fq ** 2).sum(-1) - 1.0
        wA = self.wq[None, :] * self.A[:, None] / eps ** 2       # (m,q)

        rF = np.einsum("mij,mjc->mic", self.G, Fn)
        rF = rF + np.einsum("mq,qi,mq,mqc->mic", wA, self.W, s, Fq)
        r = self._scatter_vector(np.einsum("mba,mb->ma", self.Rb, rF.reshape(self.m, 6)))
        if not jacobian:
            return r

        eye = np.eye(2)
        JF = np.einsum("mij,cd->micjd", self.G, eye)
        JF = JF + np.einsum("mq,qi,qj,mq,cd->micjd", wA, self.W, self.W, s, eye)
        JF = JF + 2 * np.einsum("mq,qi,qj,mqc,mqd->micjd", wA, self.W, self.W, Fq, Fq)
        JF = JF.reshape(self.m, 6, 6)
        Jg = np.einsum("mba,mbc,mcd->mad", self.Rb, JF, self.Rb)
        return r, self._scatter_matrix(Jg)
