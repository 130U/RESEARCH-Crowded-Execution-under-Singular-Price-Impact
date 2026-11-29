"""Accuracy of the Galerkin constants against the closed forms (power kernel, lambda=T=1).

For each exponent and grid size the script prints the relative errors of c_6, c_0 and c_1, and the smallest
cell mass of the discrete residual schedule.

The discrete solution is the Galerkin solution in the space of piecewise-constant rates, which is not
constrained to be nonnegative.  For gamma = 0.26 one of its cells, the second from the deadline, carries a
small negative mass (-0.020, -0.014, -0.010 for n = 200, 400, 800): next to the deadline the density of m_0
grows like (T-t)^(gamma-1), and the discrete solution oscillates over the last three cells.  The oscillation
decreases as the grid is refined and does not affect the constants.  The schedule m_0 itself is nonnegative
(Theorem 2.4).
"""
import numpy as np
from game import F_power, grid, causal_matrix, modes, c_const, c_dev
for g in (0.26, 0.42, 0.48):
    for n in (200, 400, 800):
        P, h = causal_matrix(F_power(g), grid(n))
        m, d, b, cN, cd, c1 = modes(P, 6)
        print(f"gamma={g} n={n}: rel.err c_6={abs(cN/c_const(g,6)-1):.1e}  c_0={abs(cd/c_dev(g)-1):.1e}  c_1={abs(c1/c_const(g,1)-1):.1e}"
              f"  smallest cell of the discrete m_0={d.min():+.2e}")
