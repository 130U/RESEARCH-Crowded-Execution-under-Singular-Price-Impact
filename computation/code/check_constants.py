"""Numbers quoted in Sections 3 and 6 that are not in the other scripts (run from this directory: python check_constants.py).

1. Closed forms for the power kernel: PoA_K for K = 1..6, the participation threshold of Proposition 6.1,
   (c_0 - kappa_N)/(c_0 - kappa_1), and the cost of a pooled coalition, N[w kappa_{K+1} + (1-w) c_0],
   w = N/((K+1)(N-K)), relative to the cooperative cost N kappa_1.
2. Proposition 3.7, permanent impact: for G = g + t^-gamma the bounds  g <= c_0 <= c_1 = g + 2 kappa~_1  and
   theta c_0 <= c_theta <= theta c_1, checked against a direct solution, and the limiting standstill costs.
"""
import numpy as np
from scipy.special import gamma as Gam

from game import F_power, F_power_perm, causal_matrix, grid, solve_unit


def p_theta(g, th):
    return g + np.arctan2(np.sin(np.pi * g), th - np.cos(np.pi * g)) / np.pi


def kappa(g, th):
    a = p_theta(g, th) - g
    return Gam(1 + g) * Gam(a) / Gam(a + g) / (1 + th)


def c0(g):
    return np.pi * g / np.sin(np.pi * g)


print("1. power kernel, N = 6")
N = 6
for g in (0.26, 0.42, 0.48):
    k1 = kappa(g, 1.0)
    poa = {K: kappa(g, float(K)) / k1 for K in range(1, 7)}
    inf = c0(g) / k1
    thr = (inf - poa[N]) / (inf - 1)
    print(f" gamma={g}: PoA_K = " + ", ".join(f"{K}:{poa[K]:.4f}" for K in poa) + f", inf:{inf:.4f}")
    print(f"   participation threshold x_i/xbar < {thr:.4f}")
    for K in range(1, N):
        w = N / ((K + 1) * (N - K))
        member = w * poa[K + 1] + (1 - w) * inf
        outsider = (N / (K + 1)) * poa[K + 1] + (1 - N / (K + 1)) * inf
        print(f"   K={K} outside, {N-K} pooled: member {member:.4f}, outsider {outsider:.4f}, race {poa[N]:.4f}")

print("2. permanent impact, G = g + t^-0.42, n = 800")
t = grid(800)
g = 0.42
P0, h = causal_matrix(F_power(g), t)
_, c1t = solve_unit(P0 + P0.T)
kt1 = c1t / 2
for perm in (1.0, 10.0, 100.0):
    P, h = causal_matrix(F_power_perm(g, perm), t)
    _, cz = solve_unit(P.T)
    _, c1 = solve_unit(P + P.T)
    row = [f"g={perm}: c0={cz:.4f} in [{perm:.4f}, {perm + 2*kt1:.4f}], c1={c1:.4f} (g+2k1~={perm + 2*kt1:.4f})"]
    for th in (2.0, 6.0):
        _, cth = solve_unit(th * P + P.T)
        k = cth / (1 + th)
        lower = (2 * th / (th + 1)) * perm / (perm + 2 * kt1)
        row.append(f"theta={th:.0f}: kappa/kappa1={k/(c1/2):.4f} >= {lower:.4f}, limit {2*th/(th+1):.4f}")
    print("  " + "; ".join(row))
print("   limiting standstill costs / cooperative cost, N = 6:")
for K in (2, 3, 4, 5, 6):
    JC = 1 + (N - 1) * K / (N * (K - 1))
    JD = 1 + (N - 1) * (K * K - N) / (N * (K - 1) * (K + 1))
    print(f"   K={K}: defector {JD:.4f}, committed {JC:.4f}")
