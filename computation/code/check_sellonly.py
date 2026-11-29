"""The game in which nobody may buy (run from this directory: python check_sellonly.py).

For the power kernel with gamma = 0.42 the equilibrium among sellers who may only sell is computed on the grid
by an extragradient iteration for the monotone variational inequality of the game.  The script prints, for
each seller, her cost against the cost in the game without the constraint, the Kuhn-Tucker conditions (the
potential is constant where she sells and at least as high elsewhere), and the time at which she stops
selling.  The example quoted in the paper after the proposition on sellers who may not buy is the first one;
it is a computation, not a theorem.
"""
import numpy as np

from game import F_power, causal_matrix, grid, solve_unit

g = 0.42


def project_simplex(v, mass):
    """Euclidean projection of v on {w >= 0, sum w = mass}."""
    if mass == 0:
        return np.zeros_like(v)
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - mass
    k = np.nonzero(u - css / (np.arange(len(v)) + 1) > 0)[0][-1]
    return np.maximum(v - css[k] / (k + 1), 0.0)


def sell_only(P, x, iters=200000, tol=1e-12):
    """Extragradient iteration for the monotone variational inequality of the constrained game."""
    n, N = P.shape[0], len(x)
    mu = np.outer(x, np.full(n, 1.0 / n))
    step = 0.4 / np.linalg.norm(P + P.T, 2) / np.sqrt(N + 1)

    def field(mu):
        M = mu.sum(axis=0)
        return (P @ M)[None, :] + mu @ P          # row i: (L M + L* mu_i) on the cells

    for it in range(iters):
        half = np.array([project_simplex(mu[i] - step * field(mu)[i], x[i]) for i in range(N)])
        new = np.array([project_simplex(mu[i] - step * field(half)[i], x[i]) for i in range(N)])
        done = np.abs(new - mu).max() < tol
        mu = new
        if done:
            break
    return mu, field(mu), it


def run(n, xs):
    t = grid(n)
    P, h = causal_matrix(F_power(g), t)
    for x in xs:
        N = len(x)
        mN, cN = solve_unit(N * P + P.T)
        m0, c0 = solve_unit(P.T)
        free = np.array([x.mean() * mN + (xi - x.mean()) * m0 for xi in x])
        cost_free = [(P @ free.sum(axis=0)) @ free[i] for i in range(N)]
        mu, U, it = sell_only(P, x)
        cost = [(P @ mu.sum(axis=0)) @ mu[i] for i in range(N)]
        print(f" n={n}, x={x}: {it} iterations")
        for i in range(N):
            act = mu[i] > 1e-9
            ci = U[i][act].min()
            off = (f"excess off the support >= {(U[i][~act] - ci).min():.1e}" if (~act).any()
                   else "sells throughout the window")
            print(f"   trader {i+1}: cost {cost[i]:.5f}, without the constraint {cost_free[i]:.5f} "
                  f"(ratio {cost[i]/cost_free[i]:.4f}; lowest rate without it {(free[i]/h).min():.3f}); potential on the "
                  f"support in [{U[i][act].min():.5f}, {U[i][act].max():.5f}], {off}; "
                  f"sells until t = {t[1:][act].max():.4f}")
        print(f"   total cost {sum(cost):.5f}, without the constraint {sum(cost_free):.5f}")


run(160, (np.array([1.5, 1.0, 0.5]), np.array([2.0, 0.5, 0.5]), np.array([1.0, 1.0, 1.0])))
run(320, (np.array([1.5, 1.0, 0.5]),))
