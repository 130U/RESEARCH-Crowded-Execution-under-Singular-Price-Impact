"""Tables 1 and 2 of the paper, from the closed forms for the power kernel (run from this directory: python tables.py).

Table 1 (Theorem 4.1, Proposition 4.2): for N = 2, 6, 20 and N -> infinity, the exponent p_N, the fraction
H_N(1/2) = m_N([0, T/2]) of the common inventory executed in the first half of the window, the price of anarchy
PoA_N = kappa_N / kappa_1, and the fraction 0.1^gamma that the residual schedule executes in the last tenth.
Table 2 (Theorem 6.2, Proposition 6.4): the standstill game with N = 6 equal traders, of whom K defect; costs of a
defector and of a committed trader divided by the cooperative cost N kappa_1.
All quantities are independent of the scale lambda T^(-gamma), so lambda = T = 1.
"""
import numpy as np
from scipy.special import betainc, gamma as Gam, polygamma

EXPONENTS = (0.26, 0.42, 0.48)


def p_theta(g, th):
    return g + np.arctan2(np.sin(np.pi * g), th - np.cos(np.pi * g)) / np.pi


def c_theta(g, th):
    p = p_theta(g, th)
    return Gam(1 + g) * Gam(p - g) / Gam(p)


def kappa(g, th):
    return c_theta(g, th) / (1 + th)


def c0(g):
    return np.pi * g / np.sin(np.pi * g)


print("Table 1: the power kernel           N=2      N=6      N=20     N=inf")
for g in EXPONENTS:
    k1 = kappa(g, 1.0)
    p = [p_theta(g, float(N)) for N in (2, 6, 20)] + [g]
    H = [betainc(pN, 1 + g - pN, 0.5) for pN in p[:3]] + [0.5 ** g]
    poa = [kappa(g, float(N)) / k1 for N in (2, 6, 20)] + [c0(g) / k1]
    print(f"gamma={g}  p_N                  " + "".join(f"{v:9.3f}" for v in p))
    print(f"            H_N(1/2)             " + "".join(f"{v:9.3f}" for v in H))
    print(f"            PoA_N                " + "".join(f"{v:9.3f}" for v in poa))
    print(f"            residual, last tenth {0.1 ** g:9.3f}")
print("bound 2N/(N+1)                   " + "".join(f"{2 * N / (N + 1):9.3f}" for N in (2, 6, 20)) + f"{2:9.3f}")

N = 6
print(f"\nTable 2: the standstill game, N = {N}  K=1      K=2      K=3      K=4      K=5      K=6")
for g in EXPONENTS:
    k1 = kappa(g, 1.0)
    vt = (1 / np.tan(np.pi * g / 2)) ** 2 / (2 * np.pi ** 2) * (polygamma(1, 0.5) - polygamma(1, (1 + g) / 2))
    defector = [1 - vt * (N - 1) ** 2 / (2 * N)]                   # Proposition 6.4, (6.6)
    committed = [1 + vt * (N - 1) / N]
    for K in range(2, N + 1):                                       # Theorem 6.2, (6.2) and (6.3)
        DK = kappa(g, float(K)) - k1
        defector.append(1 + (N - 1) * (K * K - N) * DK / ((K - 1) ** 2 * N * k1))
        if K < N:
            committed.append(1 + (N - 1) * K * (K + 1) * DK / ((K - 1) ** 2 * N * k1))
    print(f"gamma={g}  defector               " + "".join(f"{v:9.3f}" for v in defector))
    print(f"            committed              " + "".join(f"{v:9.3f}" for v in committed))
