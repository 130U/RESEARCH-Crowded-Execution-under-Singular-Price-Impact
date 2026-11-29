"""Proposition 6.4, the lone defector for the power kernel (lambda = T = 1).

1. vartheta = kappa''(1)/kappa_1 by finite differences of the explicit kappa_theta, against the closed form (6.7).
2. Lone defector: sign change t*, and mu([0,t*]).
3. c'(1) = c_1/2.
"""
import numpy as np
from scipy.special import gamma as Ga, polygamma, betainc, beta as Be
from scipy.integrate import quad


def p_theta(th, g):
    return g + np.angle(th - np.cos(np.pi * g) + 1j * np.sin(np.pi * g)) / np.pi


def c_theta(th, g):
    p = p_theta(th, g)
    return Ga(1 + g) * Ga(p - g) / Ga(p)


def kappa(th, g):
    return c_theta(th, g) / (1 + th)


tri = lambda x: polygamma(1, x)

for g in (0.26, 0.42, 0.48):
    h = 1e-4
    k1 = kappa(1, g)
    kpp = (kappa(1 + h, g) - 2 * k1 + kappa(1 - h, g)) / h**2
    cp = (c_theta(1 + h, g) - c_theta(1 - h, g)) / (2 * h)
    cot = 1 / np.tan(np.pi * g / 2)
    formA = (tri(0.5) - tri((1 + g) / 2)) * cot**2 / (2 * np.pi**2)
    # lone defector, N = 6
    N = 6
    n = N - 1
    a = (1 - g) / 2
    tstar = 1 / (1 + np.exp(-2 * np.pi * np.tan(np.pi * g / 2) / n))
    dens = lambda u: (1 - n * cot / (2 * np.pi) * np.log(u / (1 - u))) * (u * (1 - u)) ** (a + g - 1) / Be((1 + g) / 2, (1 + g) / 2)
    sold, _ = quad(dens, 0, tstar, limit=200)
    JD = N * k1 * (1 - formA * n**2 / (2 * N))
    print(f"gamma={g}: vartheta FD={kpp / k1:.6f}  closed form={formA:.6f}; "
          f"c'(1)={cp:.6f} vs c1/2={c_theta(1, g) / 2:.6f}; t*={tstar:.4f}, mu[0,t*]={sold:.4f}; "
          f"JD/(N k1)={JD / (N * k1):.4f}")
