"""Galerkin solver for execution games with a singular decay kernel.

Strategies are piecewise-constant trading rates on a (possibly graded) grid.
All double integrals of the kernel over pairs of cells are exact: with
F(x) = int_0^x (x-u) G(u) du, a source cell [a,b] to the left of a target cell
[c,d] contributes F(d-a) - F(c-a) - F(d-b) + F(c-b), and the ordered integral
over one cell of width h is F(h).
"""
import numpy as np
from scipy.special import beta as B, exp1, gammainc, gamma as Gam


# ---------------------------------------------------------------- kernels
def F_power(g):
    return lambda x: np.where(x > 0, np.abs(x) ** (2 - g) / ((1 - g) * (2 - g)), 0.0)


def F_E1(x):
    """G(t) = E_1(t) (logarithmic singularity)."""
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    m = x > 0
    xm = x[m]
    out[m] = 0.5 * xm**2 * exp1(xm) + xm * (1 - np.exp(-xm)) - 0.5 * (1 - (1 + xm) * np.exp(-xm))
    return out


def F_mix(x):
    """G(t) = t^-0.3 exp(-2t) + 0.5 t^-0.7."""
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    m = x > 0
    xm = x[m]
    lg = lambda a, z: gammainc(a, z) * Gam(a)  # lower incomplete gamma
    out[m] = xm * lg(0.7, 2 * xm) / 2**0.7 - lg(1.7, 2 * xm) / 2**1.7 + 0.5 * xm**1.3 / (0.3 * 1.3)
    return out


def F_power_perm(g, perm):
    """G(t) = t^-g + perm  (power law plus a permanent component)."""
    Fp = F_power(g)
    return lambda x: Fp(x) + np.where(x > 0, perm * np.asarray(x, float) ** 2 / 2, 0.0)


# ---------------------------------------------------------------- grid and matrix
def grid(n, graded=True):
    j = np.arange(n + 1)
    return np.sin(np.pi * j / (2 * n)) ** 2 if graded else j / n


def causal_matrix(F, t):
    """P[i,j] = (1/(h_i h_j)) * iint_{t in cell i, s in cell j, s<t} G(t-s) ds dt."""
    a, b = t[:-1], t[1:]
    h = b - a
    d, c = b[:, None], a[:, None]          # target cell i = [c,d]
    aa, bb = a[None, :], b[None, :]        # source cell j = [aa,bb]
    M = F(d - aa) - F(c - aa) - F(d - bb) + F(c - bb)
    M = np.tril(M, -1)
    M[np.diag_indices_from(M)] = F(h)
    return M / (h[:, None] * h[None, :]), h


def solve_unit(Aop, forcing=None):
    """Solve Aop m + forcing = eta*1, sum(m)=1.  Returns (m, eta)."""
    n = Aop.shape[0]
    rhs = np.zeros(n + 1)
    if forcing is not None:
        rhs[:n] = -forcing
    rhs[n] = 1.0
    K = np.block([[Aop, -np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    sol = np.linalg.solve(K, rhs)
    return sol[:n], sol[n]


def modes(P, N):
    """Unit crowd schedule m_N, residual schedule d, planner schedule b, and constants."""
    m, cN = solve_unit(N * P + P.T)
    d, cd = solve_unit(P.T)
    b, c1 = solve_unit(P + P.T)
    return m, d, b, cN, cd, c1


# ---------------------------------------------------------------- closed forms (power law)
def p_exponent(g, N):
    return g + np.arctan2(np.sin(np.pi * g), N - np.cos(np.pi * g)) / np.pi


def c_const(g, N):
    p = p_exponent(g, N)
    q = 1 + g - p
    return B(p - g, q) / B(p, q)


def c_dev(g):
    return np.pi * g / np.sin(np.pi * g)
