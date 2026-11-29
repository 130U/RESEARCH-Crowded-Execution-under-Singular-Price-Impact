"""Theorem 6.3(i): the first trader to leave full cooperation, for several kernels.

With N traders of unit inventory on the cooperative schedule m_1, a trader who moves to
    m_1 + s (m_theta - m_1),   s = (N-1)/(2 x_theta),   x_theta = (theta-1)/(theta+1),
pays  N kappa_1 - (N-1)^2 Delta_theta/(4 x_theta^2),  and each of the others pays
N kappa_1 + (N-1) Delta_theta/(2 x_theta^2).  Checked against a direct evaluation of the costs on the grid, for a
power kernel, a kernel that is not completely monotone, and a finite-range kernel.
Also: the gain increases as theta decreases to 1 (Proposition 3.5), and for the power kernel it tends to the gain
of the best response of Proposition 6.4,  vartheta kappa_1 (N-1)^2 / 2.
"""
import numpy as np
from scipy.special import polygamma

from game import F_power, causal_matrix, solve_unit
from kernels import F_tent, F_cut, scaled, add, grid_graded

n = 300
t = grid_graded(n)
for name, F in (("power 0.42", F_power(0.42)), ("power 0.7 + tent", add(F_power(0.7), F_tent(5.0, 0.3))),
                ("finite range", scaled(F_cut(0.5), 0.4))):
    P, h = causal_matrix(F, t)
    m1, c1 = solve_unit(P + P.T)
    k1 = c1 / 2
    worst = 0.0
    for N in (2, 6, 13, 40):
        gains = []
        for th in (1.02, 1.1, 1.5, 2.0, 4.0, 20.0):
            mt, ct = solve_unit(th * P + P.T)
            D = ct / (1 + th) - k1
            x = (th - 1) / (th + 1)
            s = (N - 1) / (2 * x)
            mu = m1 + s * (mt - m1)
            M = (N - 1) * m1 + mu
            JD, JC = mu @ (P @ M), m1 @ (P @ M)
            JDf = N * k1 - (N - 1) ** 2 * D / (4 * x * x)
            JCf = N * k1 + (N - 1) * D / (2 * x * x)
            worst = max(worst, abs(JD - JDf) / (N * k1), abs(JC - JCf) / (N * k1))
            # the stated s is the best multiple of m_theta - m_1
            for ds in (-0.05, 0.05):
                mu2 = m1 + (s + ds) * (mt - m1)
                assert mu2 @ (P @ ((N - 1) * m1 + mu2)) > JD
            gains.append((N * k1 - JD) / (N * k1))
        assert all(g > 0 for g in gains) and all(np.diff(gains) <= 1e-9), gains
        if N == 6:
            print(f"   {name:18s} N=6: gain / (N kappa_1) for theta = 1.02, 1.1, 1.5, 2, 4, 20: {np.round(gains, 4)}")
    print(f"   {name:18s} max relative deviation from the formulas: {worst:.1e}; gain positive and decreasing in theta")

g = 0.42
vartheta = (1 / np.tan(np.pi * g / 2)) ** 2 / (2 * np.pi ** 2) * (polygamma(1, 0.5) - polygamma(1, (1 + g) / 2))
print(f"\n   power 0.42: limit of the gain as theta -> 1, N=6: vartheta (N-1)^2/(2N) = {vartheta * 25 / 12:.4f}"
      f"   (Proposition 6.4: the lone defector saves this fraction)")
