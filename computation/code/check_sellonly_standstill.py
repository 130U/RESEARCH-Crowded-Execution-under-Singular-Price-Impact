"""A lone defector who may only sell (run from this directory: python check_sellonly_standstill.py).

N - 1 traders keep the cooperative schedule m_1 and one trader chooses a nonnegative schedule of unit mass.
Her cost is J(nu) = (N-1) A(m_1, nu) + E(nu)/2.  For the power kernel the script computes the minimum on the
grid by a projected gradient iteration and checks the statements of the proposition on leaving without
purchases:

  (N-2)(c_0 - kappa_1) <= sup_theta Delta_theta ((N-1)/x_theta - 1) <= N kappa_1 - J < (N-1) kappa_1,
  the extra cost of a committed trader is at least (N kappa_1 - J)/(N-1),
  J is of the order N^(2 gamma/(1+gamma)).

Each line prints the four terms of the first chain in that order, with the supremum taken over a list of values
of theta, and then the two sides of the second statement.  The proposition is proved in the paper; this is a
check.
"""
import numpy as np

from game import F_power, causal_matrix, grid, solve_unit


def project_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    k = np.nonzero(u - css / (np.arange(len(v)) + 1) > 0)[0][-1]
    return np.maximum(v - css[k] / (k + 1), 0.0)


def best_sell_only(P, m1, N, iters=400000, tol=1e-13):
    """Minimize (N-1) m1' P' nu + nu' P nu over the simplex (masses on the cells)."""
    E = P + P.T
    lin = (N - 1) * (P @ m1)
    step = 1.0 / np.linalg.norm(E, 2)
    nu = m1.copy()
    y, tk = nu.copy(), 1.0
    for _ in range(iters):                       # accelerated projected gradient
        new = project_simplex(y - step * (lin + E @ y))
        tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
        y = new + (tk - 1) / tn * (new - nu)
        done = np.abs(new - nu).max() < tol
        nu, tk = new, tn
        if done:
            break
    return nu, lin @ nu + 0.5 * nu @ E @ nu


n = 400
t = grid(n)
for g in (0.26, 0.42, 0.48):
    P, h = causal_matrix(F_power(g), t)
    m1, c1 = solve_unit(P + P.T)
    _, c0 = solve_unit(P.T)
    k1 = c1 / 2
    print(f"gamma={g}: kappa_1={k1:.5f}, c_0={c0:.5f}")
    prev = None
    for N in (2, 3, 6, 12, 24, 48, 96):
        nu, J = best_sell_only(P, m1, N)
        saving = N * k1 - J
        sup = (N - 2) * (c0 - k1)                    # the value for theta -> infinity (the schedule m_infinity)
        for th in (1.2, 1.5, 2, 3, 5, 10, 30, 100, 1000):
            _, cth = solve_unit(th * P + P.T)
            x = (th - 1) / (th + 1)
            sup = max(sup, (cth / (1 + th) - k1) * ((N - 1) / x - 1))
        extra = -(P @ m1) @ (nu - m1)             # additional cost of a committed trader
        slope = "" if prev is None else f", local exponent {np.log(J / prev[1]) / np.log(N / prev[0]):.3f}"
        ok = (N - 2) * (c0 - k1) <= sup + 1e-9 and sup <= saving + 1e-7 and saving < (N - 1) * k1 and extra >= saving / (N - 1) - 1e-9
        print(f"  N={N:3d}: J={J:9.5f} ({J/(N*k1):.4f} of the cooperative cost)  bounds on the saving:"
              f" {(N-2)*(c0-k1):8.5f} <= {sup:8.5f} <= saving={saving:9.5f} < {(N-1)*k1:9.5f}"
              f"  extra per committed trader={extra:.5f} >= {saving/(N-1):.5f}  stops at t={t[1:][nu > 1e-10].max():.4f}"
              f"{slope}  {'ok' if ok else 'VIOLATED'}")
        prev = (N, J)
    print(f"  predicted exponent 2 gamma/(1+gamma) = {2*g/(1+g):.3f}")

print("grid refinement, gamma = 0.42, N = 6")
for n in (400, 800):
    t = grid(n)
    P, h = causal_matrix(F_power(0.42), t)
    m1, c1 = solve_unit(P + P.T)
    nu, J = best_sell_only(P, m1, 6)
    extra = -(P @ m1) @ (nu - m1)
    print(f"  n={n}: J/(N kappa_1)={J/(3*c1):.4f}, committed trader pays {(3*c1+extra)/(3*c1):.4f} of the cooperative cost, "
          f"stops at t={t[1:][nu > 1e-10].max():.4f}")
