"""Laplacian initial guess + damped Newton for the Ginzburg-Landau equations."""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .fem import CrossFieldFEM


@dataclass
class CrossFieldResult:
    x: np.ndarray
    eps: float
    fem: CrossFieldFEM
    history: list = field(default_factory=list)   # (eps, iter, energy, |r|_inf, step)


def boundary_values(mesh):
    """Dirichlet values: cross aligned with the edge, i.e. (1, 0) in its frame."""
    x = np.zeros(2 * mesh.n_edges)
    x[0::2] = 1.0
    return x


def free_mask(mesh):
    free_edge = ~mesh.fixed_edge
    mask = np.zeros(2 * mesh.n_edges, dtype=bool)
    mask[0::2] = free_edge
    mask[1::2] = free_edge
    return mask


def normalize(x, floor=1e-12):
    v = x.reshape(-1, 2)
    n = np.linalg.norm(v, axis=1)
    out = v.copy()
    ok = n > floor
    out[ok] /= n[ok, None]
    out[~ok] = (1.0, 0.0)
    return out.reshape(-1)


def laplace_init(fem, normalize_result=True):
    """Section 4.2: solve the vector Laplace problem with Dirichlet data."""        
    mesh = fem.mesh
    x = boundary_values(mesh)
    free = free_mask(mesh)
    K = fem.stiffness().tocsr()
    Kff = K[free][:, free].tocsc()
    rhs = -K[free][:, ~free] @ x[~free]
    x[free] = spsolve(Kff, rhs)
    return normalize(x) if normalize_result else x


def newton(fem, x, eps, free, tol=1e-9, max_iter=100, verbose=False, history=None):
    """Damped Newton (Levenberg-Marquardt style).

    Step: (J + mu M) d = -r with M the (diagonal) CR mass matrix. mu is raised when
    the step is not a sufficient energy decrease (indefinite J, flat modes) and
    lowered after a full successful step.
    """
    x = x.copy()
    mass = fem.mass_diag()[free]
    Md = sp.diags(mass)
    mu = 0.0
    mu_min = None
    for it in range(max_iter):
        print(f"GLM: iteration {it} of newton scheme")
        r, J = fem.residual_jacobian(x, eps)
        E = fem.energy(x, eps)
        rf = r[free]
        nr = np.abs(rf).max() if rf.size else 0.0
        if history is not None:
            history.append((eps, it, E, nr, np.nan))
        if verbose:
            print(f"  eps={eps:.4g} it={it:3d} E={E:.8g} |r|={nr:.3e} mu={mu:.1e}")
        if nr < tol:
            return x, True
        Jff = J[free][:, free].tocsc()
        if mu_min is None:
            mu_min = 1e-8 * max(np.abs(Jff.diagonal()).mean(), 1e-12) / max(mass.mean(), 1e-300)
        mu = max(mu, mu_min)
        accepted = False
        for _ in range(30):
            d = spsolve((Jff + mu * Md).tocsc(), -rf)
            slope = rf @ d
            if np.all(np.isfinite(d)) and slope < 0:
                xn = x.copy()
                xn[free] += d
                En = fem.energy(xn, eps)
                if En <= E + 1e-4 * slope:
                    accepted = True
                    mu = max(mu / 5.0, mu_min)
                    t = 1.0
                    break
            mu *= 10.0
        if not accepted:
            return x, nr < 1e-6        # stalled at round-off level: treat as converged
        x = xn
        if history is not None:
            history[-1] = history[-1][:4] + (t,)
    return x, False


def escape_saddle(fem, x, eps, free, neg_tol=1e-4, verbose=False):
    """If the Hessian has a clearly negative direction (x is a saddle, not a minimum),
    move along it. Returns (x_new, moved)."""
    from scipy.sparse.linalg import eigsh
    _, J = fem.residual_jacobian(x, eps)
    mass = fem.mass_diag()[free]
    Jff = J[free][:, free].tocsc()
    dinv = 1.0 / np.sqrt(mass)
    A = sp.diags(dinv) @ Jff @ sp.diags(dinv)
    lam, vec = eigsh(A, k=1, which="SA", tol=1e-6)
    lam, v = lam[0], dinv * vec[:, 0]
    if verbose:
        print(f"  smallest Hessian eigenvalue (mass-normalised): {lam:.3e}")
    if lam > -neg_tol:
        return x, False
    v = v / np.abs(v).max()
    E0 = fem.energy(x, eps)
    best, best_x = E0, None
    for s in (0.4, 0.2, 0.1, 0.05):
        for sgn in (1, -1):
            xn = x.copy()
            xn[free] += sgn * s * v
            En = fem.energy(xn, eps)
            if En < best:
                best, best_x = En, xn
        if best_x is not None:
            break
    return (best_x, True) if best_x is not None else (x, False)


def solve_cross_field(mesh, eps=None, eps_factors=(8, 4, 2, 1), tol=1e-9,
                      max_iter=100, verbose=False, fem=None, saddle_checks=1):
    """Compute the Ginzburg-Landau cross field.

    eps          final coherence length (default 2 * mean edge length, as in the paper)
    eps_factors  continuation: eps * factor, in order, ending with factor 1
    saddle_checks max number of "converged point is a saddle -> escape" rounds
    """
    if eps is None:
        eps = 2.0 * mesh.h
    fem = fem or CrossFieldFEM(mesh)
    free = free_mask(mesh)
    x = laplace_init(fem)
    history = []
    for k in eps_factors:
        x, ok = newton(fem, x, eps * k, free, tol=tol, max_iter=max_iter,
                       verbose=verbose, history=history)
        if not ok:
            print(f"warning: Newton did not converge for eps={eps * k:.4g}")
    for _ in range(saddle_checks):
        print("GLM: started saddle checks...")
        x, moved = escape_saddle(fem, x, eps, free, verbose=verbose)
        if not moved:
            break
        x, ok = newton(fem, x, eps, free, tol=tol, max_iter=max_iter,
                       verbose=verbose, history=history)
        if not ok:
            print("warning: Newton did not converge after saddle escape")
    return CrossFieldResult(x, eps, fem, history)
