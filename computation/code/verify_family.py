"""Checks for the one-parameter family m_theta and the standstill game.

A. Theorem 4.1 and Propositions 3.1 and 3.2: closed forms for the power kernel, time reversal theta <-> 1/theta,
   Gram identity
B. Theorem 6.2 and Proposition 6.4: standstill costs, closed forms against a direct numerical solution
C. Theorems 3.4 and 5.3 on kernels that satisfy condition (H): m_theta([0,t]) nondecreasing in theta, the
   displacement L m_theta nondecreasing in t, kappa_theta increasing on [1, infinity)
"""
import numpy as np
from scipy.special import gamma as Gam, polygamma

from game import F_E1, F_mix, F_power, F_power_perm, causal_matrix, grid, solve_unit

rng = np.random.default_rng(1)


def p_theta(g, th):
    a = np.arctan2(np.sin(np.pi * g), th - np.cos(np.pi * g)) / np.pi
    return g + a


def c_theta(g, th):
    a = p_theta(g, th) - g
    return Gam(1 + g) * Gam(a) / Gam(a + g)


def mode(P, th):
    return solve_unit(th * P + P.T)


print("== A. family: closed forms, duality, Gram identity")
g = 0.42
P, h = causal_matrix(F_power(g), grid(1200))
for th in (0.0, 0.2, 0.5, 1.0, 2.0, 6.0):
    m, c = mode(P, th)
    line = f"  theta={th:4.1f}  p={p_theta(g, th):.6f}  c closed={c_theta(g, th):.6f}  c numeric={c:.6f}"
    if th > 0:
        line += f"  duality c(1/th)*th/c(th)={c_theta(g, 1/th)*th/c_theta(g, th):.12f}  p(1/th)+p(th)-(1+g)={p_theta(g,1/th)+p_theta(g,th)-1-g:.1e}"
    print(line)
for name, F in (("power 0.42", F_power(g)), ("E1", F_E1), ("mix", F_mix)):
    P, h = causal_matrix(F, grid(1200))
    worst = 0.0
    for th, ph in ((0.0, 3.0), (0.0, 0.5), (2.0, 6.0), (0.3, 5.0), (1.0, 4.0), (0.25, 2.0)):
        mt, ct = mode(P, th)
        mp, cp = mode(P, ph)
        lhs = mp @ P @ mt                      # <L m_theta, m_phi>
        rhs = (ph * ct - cp) / (th * ph - 1)
        worst = max(worst, abs(lhs - rhs) / abs(rhs))
    # reflection: m_{1/theta} is the mirror image of m_theta (grid is symmetric)
    m2, c2 = mode(P, 2.0)
    mh, ch = mode(P, 0.5)
    print(f"  {name:11s} Gram identity max rel. error {worst:.1e};  mirror: max|m_(1/2) - reflect(m_2)| = {np.abs(mh - m2[::-1]).max():.1e},"
          f"  c_(1/2)*2/c_2 = {2*ch/c2:.10f}")

print("== B. standstill game: closed forms vs direct solution (committed traders on the planner schedule)")
for name, F in (("power 0.42", F_power(0.42)), ("E1", F_E1)):
    P, h = causal_matrix(F, grid(1200))
    b, c1 = mode(P, 1.0)
    worst = 0.0
    for N in (3, 6, 20):
        for K in range(2, N + 1):
            mK, cK = mode(P, float(K))
            A = (N - 1) / (K - 1)
            JD_closed = c1 / 2 + A * (cK - c1) - A**2 * (cK / (K + 1) - c1 / 2)
            JC_closed = K * A * (cK - c1) / (K - 1) - (A - 1) * c1 / 2
            mu_closed = ((N - 1) * mK - (N - K) * b) / (K - 1)
            mu, _ = solve_unit(K * P + P.T, forcing=(N - K) * (P @ b))
            tot = K * mu + (N - K) * b
            JD, JC = mu @ P @ tot, b @ P @ tot
            worst = max(worst, abs(JD - JD_closed) / abs(JD), abs(JC - JC_closed) / abs(JC) if K < N else 0,
                        np.abs(np.cumsum(mu) - np.cumsum(mu_closed)).max())
    print(f"  {name:11s} max discrepancy over N in (3,6,20), 2<=K<=N: {worst:.1e}")

print("   lone defector (K=1), power kernel: J_D = N c1/2 - (N-1)^2 c''(1)/4,  J_C = N c1/2 + (N-1) c''(1)/2")
for g in (0.26, 0.42, 0.48):
    P, h = causal_matrix(F_power(g), grid(1200))
    b, c1 = mode(P, 1.0)
    e = 1e-4
    c2nd = (c_theta(g, 1 + e) - 2 * c_theta(g, 1) + c_theta(g, 1 - e)) / e**2
    cot = 1 / np.tan(np.pi * g / 2)
    vartheta = cot**2 * (polygamma(1, 0.5) - polygamma(1, (1 + g) / 2)) / (2 * np.pi**2)     # formula (6.7)
    out = []
    for N in (3, 6, 20):
        mu, _ = solve_unit(P + P.T, forcing=(N - 1) * (P @ b))
        tot = mu + (N - 1) * b
        JD, JC = mu @ P @ tot, b @ P @ tot
        coop = N * c1 / 2
        out.append(f"N={N}: D {JD/coop:.4f}/{1 - (N-1)**2*c2nd/(4*coop):.4f}  C {JC/coop:.4f}/{1 + (N-1)*c2nd/(2*coop):.4f}")
    print(f"  g={g}: c''(1)/c1 numeric={c2nd/c_theta(g,1):.6f} closed={vartheta:.6f} | " + " | ".join(out))

print("== C. kernels under condition (H): U_theta increasing in theta; displacement L m_theta nondecreasing; kappa_theta increasing")
kernels = {"power 0.26": F_power(0.26), "E1": F_E1, "mix": F_mix, "power0.42+1": F_power_perm(0.42, 1.0),
           "power 0.8": F_power(0.8)}
thetas = [1.0, 1.5, 2.0, 4.0, 8.0, 32.0]
for name, F in kernels.items():
    t = grid(800)
    P, h = causal_matrix(F, t)
    Us, kap, incr = [], [], []
    for th in thetas:
        m, c = mode(P, th)
        Us.append(np.cumsum(m))
        kap.append(c / (th + 1))
        V = P @ m                              # cell averages of L m_theta
        mid = 0.5 * (t[1:-1] + t[2:])          # points between consecutive cells
        inner = (mid > 0.01) & (mid < 0.99)    # cells next to the endpoints do not resolve the singular rate there
        incr.append(np.min(np.diff(V)[inner]) / np.max(V))
    dU = min(np.min(Us[i + 1] - Us[i]) for i in range(len(thetas) - 1))
    print(f"  {name:12s} min over t of U_theta' - U_theta (theta'>theta): {dU:+.1e};  min relative increment of L m_theta on (0.01, 0.99): {min(incr):+.1e};"
          f"  kappa increasing: {bool(np.all(np.diff(kap) > 0))}")
