"""Checks of Theorems 6.2 and 6.3 and of Proposition 3.5, for several kernels.

With Delta_K = kappa_K - kappa_1, x_theta = (theta-1)/(theta+1), A = (N-1)/(K-1):
  (F)  J_D = N kappa_1 + (N-1)(K^2-N) Delta_K/(K-1)^2,   J_C = N kappa_1 + (N-1) K (K+1) Delta_K/(K-1)^2
  (CS) Delta_theta / x_theta^2 is nonincreasing in theta on (1, infinity)   [Cauchy-Schwarz for m_theta - m_1]
Consequences tested: defectors beat cooperation iff K^2 < N;  J_D increasing in K;  J_D(K) < J_C(K-1);
committed pay more than in the race when K(3N+1) >= N(N-1).

1. (F) against a direct solution of the partially committed game, for three kernels (Galerkin, exact in V_n).
2. (CS) for several kernels, including two that do not satisfy condition (H) of Section 5.
3. the consequences, from the closed forms of the power kernel, for all N <= 200.
"""
import numpy as np
from scipy.special import gamma as Ga

from game import F_power, F_E1, causal_matrix, solve_unit
from kernels import F_tent, F_cut, scaled, add, grid_graded

print("=== 1. formulas (F) against a direct solve of the game with N-K committed traders")
n = 250
t = grid_graded(n)
for name, F in (("power 0.42", F_power(0.42)), ("power 0.7 + tent", add(F_power(0.7), F_tent(5.0, 0.3))),
                ("finite range", scaled(F_cut(0.5), 0.4))):
    P, h = causal_matrix(F, t)
    S = P + P.T
    m1, c1 = solve_unit(S); k1 = c1 / 2
    worst = 0.0
    for N, K in ((6, 2), (6, 3), (9, 3), (16, 4), (12, 7), (5, 5)):
        mK, cK = solve_unit(K * P + P.T); DK = cK / (K + 1) - k1
        # direct: defectors' common strategy mu solves (K P + P^T) mu + (N-K) P m1 = eta, mass 1
        mu, eta = solve_unit(K * P + P.T, forcing=(N - K) * (P @ m1))
        M = K * mu + (N - K) * m1
        JD, JC = mu @ (P @ M), m1 @ (P @ M)
        JDf = N * k1 + (N - 1) * (K * K - N) * DK / (K - 1) ** 2
        JCf = N * k1 + (N - 1) * K * (K + 1) * DK / (K - 1) ** 2
        worst = max(worst, abs(JD - JDf) / (N * k1), abs(JC - JCf) / (N * k1) if K < N else 0.0)
        if (N, K) in ((9, 3), (16, 4)):
            print(f"   {name}: N={N}, K={K} (K^2 = N): J_D/(N kappa_1) = {JD / (N * k1):.12f}")
    print(f"   {name}: max relative deviation of (F) from the direct solve = {worst:.1e}")

print("\n=== 2. (CS): Delta_theta / x_theta^2 nonincreasing")
thetas = np.array([1.05, 1.2, 1.5, 2, 3, 4, 6, 10, 20, 60, 300.0])
kernels = {"power 0.26": F_power(0.26), "power 0.42": F_power(0.42), "E1": F_E1,
           "finite range ((t/0.4)^-0.5-1)_+": scaled(F_cut(0.5), 0.4),
           "0.01 t^-0.5 + 10 tent(0.2)": add(lambda x: 0.01 * F_power(0.5)(x), F_tent(10.0, 0.2))}
for name, F in kernels.items():
    P, h = causal_matrix(F, t)
    k1 = solve_unit(P + P.T)[1] / 2
    vals = []
    for th in thetas:
        c = solve_unit(th * P + P.T)[1]
        vals.append((c / (1 + th) - k1) / ((th - 1) / (th + 1)) ** 2 / k1)
    vals = np.array(vals)
    c0 = solve_unit(P.T)[1]
    print(f"   {name:34s}: {np.round(vals, 4)}  limit {(c0 - k1) / k1:.4f}  nonincreasing: {bool(np.all(np.diff(vals) <= 1e-9))}")

print("\n=== 3. consequences for the power kernel, all 2 <= K <= N <= 200")


def kap(g, th):
    p = g + np.arctan2(np.sin(np.pi * g), th - np.cos(np.pi * g)) / np.pi
    return Ga(1 + g) * Ga(p - g) / Ga(p) / (1 + th)


for g in (0.1, 0.26, 0.42, 0.48, 0.8):
    k1 = kap(g, 1.0)
    bad = {"sqrtN": 0, "incr": 0, "join": 0, "race": 0}
    for N in range(2, 201):
        JD = {}; JC = {}
        for K in range(2, N + 1):
            DK = kap(g, float(K)) - k1
            JD[K] = N * k1 + (N - 1) * (K * K - N) * DK / (K - 1) ** 2
            JC[K] = N * k1 + (N - 1) * K * (K + 1) * DK / (K - 1) ** 2
            if (JD[K] < N * k1 - 1e-13) != (K * K < N): bad["sqrtN"] += 1
            if K >= 3 and not JD[K] > JD[K - 1]: bad["incr"] += 1
            if K >= 3 and not JD[K] < JC[K - 1]: bad["join"] += 1
            if K < N and K * (3 * N + 1) >= N * (N - 1) and not JC[K] > N * kap(g, float(N)): bad["race"] += 1
    print(f"   gamma={g}: violations {bad}")
