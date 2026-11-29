"""Check of Proposition 5.4, the counterexample outside condition (H).

Kernel G_eps(t) = eps * t^(-gamma) + (1 - t)_+ on the window [0, T], with log 2 < T <= 1.
Claim (proved in the paper by letting eps -> 0):
  * every weak limit point u of m_theta has distribution function
        U(t) = 1/(theta+1) + C exp(k t),  k = (theta+1)/(theta-1),  on (0, T)   (theta > 1),
    and U = 1/2 on (0, T) for theta = 1;
  * the limiting displacement is U(t) - int_0^t U, with derivative (2U - 1)/(theta - 1);
  * U(0+) <= 1/(theta+1) + theta/(theta+1) * exp(-k T) < 1/2 when T > T*(theta) = x log(1 + 1/x), x = (theta-1)/(theta+1).
Hence for small eps the displacement is not monotone and m_theta([0,t]) < m_1([0,t]) for small t.

The script also prints the smallest cell mass of each discrete schedule.  The discrete solution is not constrained
to be nonnegative.  Next to the endpoints, where the cells have width of order 1e-6 T, it oscillates from cell to
cell, and a single cell can carry a negative mass of order 1e-6 (here for T = 0.4, theta = 6).  The distribution
functions and displacements printed below agree to about three digits when n is halved or doubled.  The schedules
m_theta themselves are nonnegative (Theorem 2.4).

The proposition is proved in the paper; this is a check.  Run from this directory:  python check_counterexample.py
"""
import numpy as np
from game import causal_matrix, grid, solve_unit


def F_kernel(eps, gamma):
    def F(x):
        x = np.asarray(x, float)
        xp = np.where(x > 0, x, 0.0)
        power = xp ** (2 - gamma) / ((1 - gamma) * (2 - gamma))
        tent = np.where(xp <= 1, xp**2 / 2 - xp**3 / 6, xp / 2 - 1.0 / 6)
        return eps * power + tent
    return F


def run(T, gamma, eps, n=1200, thetas=(1.0, 2.0, 6.0)):
    t = T * grid(n)
    P, h = causal_matrix(F_kernel(eps, gamma), t)
    mid = 0.5 * (t[:-1] + t[1:])
    out = {}
    for th in thetas:
        m, c = solve_unit(th * P + P.T)
        path = P @ m                       # cell averages of the displacement L m_theta
        U = np.cumsum(m)
        out[th] = (m, c, path, U)
    print(f"T={T}, gamma={gamma}, eps={eps}, n={n}")
    for th in thetas:
        m, c, path, U = out[th]
        inner = (mid > 0.1 * T) & (mid < 0.9 * T)
        dpath = np.diff(path[inner])
        k1 = np.searchsorted(mid, 0.05 * T)
        k2 = np.searchsorted(mid, 0.5 * T)
        k3 = np.searchsorted(mid, 0.95 * T)
        msg = (f"  theta={th:4.1f}: min cell mass {m.min():+.2e}; U(0.05T)={U[k1]:.4f} U(0.5T)={U[k2]:.4f}; "
               f"path at 0.1T,0.5T,0.9T = {path[np.searchsorted(mid, 0.1*T)]:.4f}, {path[k2]:.4f}, "
               f"{path[np.searchsorted(mid, 0.9*T)]:.4f}; share of decreasing steps on (0.1T,0.9T): "
               f"{np.mean(dpath < 0):.2f}")
        print(msg)
        if th > 1:
            k = (th + 1) / (th - 1)
            bound = 1 / (th + 1) + th / (th + 1) * np.exp(-k * T * 0.95)
            print(f"           bound on limit U(0.05T): {bound:.4f}   (U_1 = 0.5);  T*(theta) = "
                  f"{(th-1)/(th+1)*np.log(2*th/(th-1)):.4f}")
    return out


if __name__ == "__main__":
    for eps in (0.1, 0.01, 0.001):
        run(1.0, 0.5, eps)
    run(0.8, 0.5, 0.001)
    # for T <= T*(theta) the proposition claims nothing; shown for contrast (the path is then monotone for theta > 1)
    run(0.4, 0.5, 0.001)
