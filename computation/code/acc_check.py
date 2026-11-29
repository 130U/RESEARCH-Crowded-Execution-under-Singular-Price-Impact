"""Accuracy of the Galerkin constants against the closed forms (power kernel, lambda=T=1)."""
import numpy as np
from game import F_power, grid, causal_matrix, modes, c_const, c_dev
for g in (0.26, 0.42, 0.48):
    for n in (200, 400, 800):
        P, h = causal_matrix(F_power(g), grid(n))
        m, d, b, cN, cd, c1 = modes(P, 6)
        print(f"gamma={g} n={n}: rel.err c_6={abs(cN/c_const(g,6)-1):.1e}  c_0={abs(cd/c_dev(g)-1):.1e}  c_1={abs(c1/c_const(g,1)-1):.1e}  min cell (resid)={d.min():.2e}")
