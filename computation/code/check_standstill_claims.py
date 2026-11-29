"""Statements of Section 6.2 for N <= 60, gamma in {0.26, 0.42, 0.48}, from the closed forms (lambda=T=1).
Costs per trader relative to the cooperative cost N*kappa_1."""
import numpy as np
from scipy.special import gamma as Ga, polygamma
def p_theta(g, th): return g + np.arctan2(np.sin(np.pi*g), th - np.cos(np.pi*g))/np.pi
def c_theta(g, th):
    p = p_theta(g, th); return Ga(1+g)*Ga(p-g)/Ga(p)
def costs(g, N, K):
    c1 = c_theta(g, 1.0); k1 = c1/2; coop = N*k1
    if K == 1:
        vt = (1/np.tan(np.pi*g/2))**2*(polygamma(1, .5) - polygamma(1, (1+g)/2))/(2*np.pi**2)
        return 1 - vt*(N-1)**2/(2*N), 1 + vt*(N-1)/N
    cK = c_theta(g, float(K)); kK = cK/(K+1); A = (N-1)/(K-1)
    JD = k1 + A*(cK-c1) - A**2*(kK-k1); JC = K*A*(cK-c1)/(K-1) - (A-1)*k1
    return JD/coop, JC/coop
for g in (0.26, 0.42, 0.48):
    bad_coop, bad_join, bad_incr, bad_nash = [], [], [], []
    for N in range(2, 61):
        D = [costs(g, N, K)[0] for K in range(1, N+1)]
        C = [costs(g, N, K)[1] for K in range(1, N)]
        nash = D[-1]
        if min(C) <= 1: bad_coop.append(N)
        # joining: defector cost with K defectors < committed cost with K-1 defectors (K>=2), and K=1 vs full cooperation
        if D[0] >= 1: bad_join.append((N, 1))
        for K in range(2, N+1):
            if D[K-1] >= C[K-2]: bad_join.append((N, K))
        if any(D[k+1] <= D[k] for k in range(N-1)): bad_incr.append(N)
        if N == 6: print(f"g={g} N=6 committed>Nash for K=", [K for K in range(1, N) if C[K-1] > nash])
    print(f"gamma={g}: committed<=coop at N={bad_coop[:5]}; joining unprofitable at {bad_join[:5]}; defector cost not increasing at N={bad_incr[:5]}")
# Theorem 6.3(vi) needs its condition K(3N+1) >= N(N-1): pairs (N, K), 2 <= K < N, in which a committed trader pays
# no more than in the race all violate it.
fails = [(N, K) for N in range(2, 61) for K in range(2, N) if costs(0.42, N, K)[1] <= costs(0.42, N, N)[0]]
outside = all(K * (3 * N + 1) < N * (N - 1) for N, K in fails)
print("gamma=0.42: committed <= race at (N,K) e.g.", fails[:8], "count", len(fails),
      "| all outside the condition of Theorem 6.3(vi):", outside)
