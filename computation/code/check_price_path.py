"""Checks of Section 5 (the price path) by quadrature and on the grid.
1. Theorem 5.2 for the power kernel: the exact Beta(p-g, 1-p) density solves the dual equation with kernel
   W = t^g sin(pi g)/(pi g) and weight 1/theta, with constant 1/c_theta  (quadrature, no discretization).
2. Theorem 5.3(i): the displacement L m_theta is nondecreasing for two completely monotone kernels that are not
   powers:  G = t^-1/2 e^-t  and  G = t^-0.3 e^-2t + 0.5 t^-0.7.
3. Condition (H) fails for a finite-range kernel: the density of m_0, read backward from the deadline, is not
   monotone.
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import beta as B, gamma as Ga, gammainc
from game import F_mix, causal_matrix, solve_unit
from kernels import F_cut, scaled, grid_graded

def p_theta(g, th):
    return g + np.arctan2(np.sin(np.pi * g), th - np.cos(np.pi * g)) / np.pi

print("=== 1. dual equation for the power kernel, exact Beta density")
for g in (0.26, 0.42, 0.7):
    kW = np.sin(np.pi * g) / (np.pi * g)
    for th in (0.4, 1.0, 6.0):
        p = p_theta(g, th); a = p - g; b = 1 - p
        dens = lambda u: u ** (a - 1) * (1 - u) ** (b - 1) / B(a, b)
        c = Ga(1 + g) * Ga(p - g) / Ga(p)
        vals = []
        for t in (0.07, 0.3, 0.5, 0.8, 0.96):
            left = quad(lambda u: kW * (t - u) ** g * dens(u), 0, t, limit=400)[0]
            right = quad(lambda u: kW * (u - t) ** g * dens(u), t, 1, limit=400)[0]
            vals.append(left / th + right)
        vals = np.array(vals)
        print(f"g={g} theta={th}: dual potential at 5 points {np.round(vals, 6)};  1/c_theta = {1 / c:.6f}")

print("\n=== 2. Theorem 5.3(i): L m_theta nondecreasing for completely monotone kernels (relative increments)")
def F_gamexp(x):
    """G = t^-1/2 e^-t:  F(x) = x*gamma(1/2,x) - gamma(3/2,x)  (lower incomplete gamma functions)."""
    x = np.asarray(x, float); xa = np.abs(x)
    val = xa * gammainc(0.5, xa) * Ga(0.5) - gammainc(1.5, xa) * Ga(1.5)
    return np.where(x > 0, val, 0.0)
for name, F in (("t^-1/2 e^-t", F_gamexp), ("t^-0.3 e^-2t + 0.5 t^-0.7", F_mix)):
    for n in (600, 1200):
        t = grid_graded(n); P, h = causal_matrix(F, t)
        res = []
        for th in (0.2, 1.0, 5.0, 20.0):
            m, c = solve_unit(th * P + P.T); pot = P @ m
            res.append(f"theta={th:g}: min incr/max {np.diff(pot).min() / pot.max():.1e}, min m {m.min():.0e}")
        print(f"{name}, n={n}: " + "; ".join(res))

print("\n=== 3. resolvent of the finite-range kernel ((t/0.4)^-0.5 - 1)_+  (rho(s) = density of m_0 at T-s, up to a constant)")
F = scaled(F_cut(0.5), 0.4); n = 1600
t = grid_graded(n); P, h = causal_matrix(F, t); mid = 0.5 * (t[1:] + t[:-1])
m0, c0 = solve_unit(P.T)
rho = (m0 / h)[::-1] / c0; s = 1 - mid[::-1]
idx = [np.argmin(abs(s - v)) for v in (0.05, 0.15, 0.3, 0.38, 0.42, 0.5, 0.6, 0.75, 0.82, 0.9)]
print("   s   :", np.round(s[idx], 3)); print("   rho :", np.round(rho[idx], 4))
print("   condition (H), i.e. rho nonincreasing on (0.01, 0.99):", bool(np.all(np.diff(rho[(s > 0.01) & (s < 0.99)]) <= 1e-9)))
