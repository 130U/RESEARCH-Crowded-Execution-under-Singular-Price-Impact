"""All figures of the paper, in one style.  Run:  python figures.py"""
import os

import numpy as np
from scipy.special import beta as B, betainc, gamma as Gam, polygamma
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from game import F_power, causal_matrix, grid, solve_unit

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

INK, MUTED, GRIDC = "#0b0b0b", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]      # light -> dark, one hue
W = 6.3                                                           # text width in inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "lines.linewidth": 1.3, "legend.frameon": False, "legend.handlelength": 2.2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 200, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=220)
    plt.close(fig)


def p_theta(g, th):
    return g + np.arctan2(np.sin(np.pi * g), th - np.cos(np.pi * g)) / np.pi


def c_theta(g, th):
    a = p_theta(g, th) - g
    return Gam(1 + g) * Gam(a) / Gam(a + g)


def kappa(g, th):
    return c_theta(g, th) / (th + 1)


def panel_label(ax, s):
    ax.text(0.0, 1.03, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=9)


g0 = 0.42
u = np.linspace(0.0, 1.0, 4001)
ui = u[1:-1]

# ------------------------------------------------------------------ Figure 1: the family m_theta
fig, ax = plt.subplots(1, 2, figsize=(W, 2.55), gridspec_kw={"wspace": 0.32})
thetas = [(0.0, r"$\theta=0$"), (1 / 6, r"$\theta=\frac{1}{6}$"), (1.0, r"$\theta=1$"), (6.0, r"$\theta=6$"),
          (np.inf, r"$\theta=\infty$")]
for (th, lab), col, ls in zip(thetas, RAMP, ("-", "--", "-", "--", "-")):
    p = g0 if np.isinf(th) else p_theta(g0, th)
    q = 1 + g0 - p
    ax[0].plot(ui, ui ** (p - 1) * (1 - ui) ** (q - 1) / B(p, q), color=col, ls=ls, label=lab)
    ax[1].plot(u, betainc(p, q, u), color=col, ls=ls)
ax[0].set_yscale("log")
ax[0].set_ylim(0.25, 40)
ax[0].set_xlabel(r"time $t/T$")
ax[0].set_ylabel(r"density of $m_\theta$")
ax[0].legend(ncol=1, loc="upper center", borderaxespad=0.2)
panel_label(ax[0], "(a) trading rates")
ax[1].plot(u, u, color=GRIDC, lw=0.8, zorder=0)
ax[1].set_xlabel(r"time $t/T$")
ax[1].set_ylabel("fraction executed")
ax[1].text(0.20, 0.80, r"$\theta=\infty$", color=INK, fontsize=8, ha="center")
ax[1].text(0.80, 0.19, r"$\theta=0$", color=INK, fontsize=8, ha="center")
ax[1].text(0.57, 0.47, r"$\theta=1$", color=INK, fontsize=8, ha="left")
panel_label(ax[1], "(b) cumulative schedules")
save(fig, "family")

# ------------------------------------------------------------------ Figure 2: price of anarchy
gs = np.linspace(0.005, 0.995, 500)
fig, ax = plt.subplots(figsize=(0.62 * W, 2.6))
ax.axvspan(0.12, 0.48, color="#f0efec", zorder=0, lw=0)
for Nn, col in zip((2, 6, 20), RAMP[1:4]):
    ax.plot(gs, kappa(gs, Nn) / kappa(gs, 1), color=col)
    ax.plot([0, 0.02], [2 * Nn / (Nn + 1)] * 2, color=col, lw=2.2, solid_capstyle="butt", clip_on=False)
ax.plot(gs, (np.pi * gs / np.sin(np.pi * gs)) / kappa(gs, 1), color=RAMP[4])
ax.plot([0, 0.02], [2, 2], color=RAMP[4], lw=2.2, solid_capstyle="butt", clip_on=False)
# labels sit on their own curves, on a patch of the background colour, at staggered abscissae
BAND = "#f0efec"
for Nn, gx in ((2, 0.30), (6, 0.36), (20, 0.27)):
    ax.text(gx, kappa(gx, Nn) / kappa(gx, 1), rf"$N={Nn}$", fontsize=8, ha="center", va="center",
            bbox=dict(facecolor=BAND, edgecolor="none", pad=1.2), zorder=5)
gx = 0.19
ax.text(gx, (np.pi * gx / np.sin(np.pi * gx)) / kappa(gx, 1), r"$N=\infty$", fontsize=8, ha="center", va="center",
        bbox=dict(facecolor=BAND, edgecolor="none", pad=1.2), zorder=5)
ax.text(0.30, 1.93, "measured exponents", fontsize=7.5, color=MUTED, ha="center")
ax.set_xlim(0, 1)
ax.set_ylim(1, 2.02)
ax.set_xlabel(r"decay exponent $\gamma$")
ax.set_ylabel("Nash cost / cooperative cost")
save(fig, "poa")

# ------------------------------------------------------------------ Figure 3: the standstill game
def standstill(g, N, K):
    """costs per trader relative to full cooperation; committed traders on the planner schedule."""
    c1 = c_theta(g, 1.0)
    coop = N * c1 / 2
    if K == 1:
        cot = 1 / np.tan(np.pi * g / 2)
        vt = cot**2 * (polygamma(1, 0.5) - polygamma(1, (1 + g) / 2)) / (2 * np.pi**2)
        return 1 - vt * (N - 1) ** 2 / (2 * N), 1 + vt * (N - 1) / N
    cK = c_theta(g, float(K))
    A = (N - 1) / (K - 1)
    JD = c1 / 2 + A * (cK - c1) - A**2 * (cK / (K + 1) - c1 / 2)
    JC = K * A * (cK - c1) / (K - 1) - (A - 1) * c1 / 2
    return JD / coop, (JC / coop if K < N else np.nan)


fig, ax = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw={"wspace": 0.42})
N = 6
b_p = (1 + g0) / 2
bU = betainc(b_p, b_p, u)
ax[0].plot(u, bU, color=ORANGE, label="committed")
# lone defector: b + (N-1) * dm/dtheta at theta = 1
slope = -1 / (2 * np.pi * np.tan(np.pi * g0 / 2))
dens_b = ui ** (b_p - 1) * (1 - ui) ** (b_p - 1) / B(b_p, b_p)
lone = dens_b * (1 + (N - 1) * slope * np.log(ui / (1 - ui)))
ax[0].plot(ui, np.cumsum(lone) * (ui[1] - ui[0]) + betainc(b_p, b_p, ui[0]), color=RAMP[4], label="one defector")
p3 = p_theta(g0, 3.0)
U3 = ((N - 1) * betainc(p3, 1 + g0 - p3, u) - (N - 3) * bU) / 2
ax[0].plot(u, U3, color=RAMP[2], ls="--", label="three defectors")
p6 = p_theta(g0, 6.0)
ax[0].plot(u, betainc(p6, 1 + g0 - p6, u), color=MUTED, ls=":", label="all race")
ax[0].axhline(1, color=GRIDC, lw=0.8, zorder=0)
ax[0].set_xlabel(r"time $t/T$")
ax[0].set_ylabel("fraction executed")
ax[0].legend(loc="lower right", fontsize=7, handlelength=1.8, borderaxespad=0.1)
panel_label(ax[0], r"(a) schedules, $N=6$")
Ks = np.arange(1, N + 1)
# the two exponents differ in marker shape as well as in colour; committed traders have open markers
for g, col, lab, mk in ((0.26, RAMP[4], r"$\gamma=0.26$", "o"), (0.42, RAMP[2], r"$\gamma=0.42$", "^")):
    vals = np.array([standstill(g, N, K) for K in Ks])
    ax[1].plot(Ks, vals[:, 0], "-", marker=mk, color=col, ms=3.8, label=lab)
    ax[1].plot(Ks[:-1], vals[:-1, 1], "--", marker=mk, color=col, ms=3.8, mfc="white")
ax[1].axhline(1, color=GRIDC, lw=0.8, zorder=0)
ax[1].set_xlabel(r"number of defectors $K$")
ax[1].set_ylabel("cost / cooperative cost")
ax[1].set_xticks(Ks)
ax[1].set_ylim(0.0, 1.62)
ax[1].text(3.05, 0.42, "defectors", fontsize=7.5)
ax[1].text(2.6, 1.50, "committed", fontsize=7.5)
ax[1].legend(loc="lower right", fontsize=7, handlelength=1.6, borderaxespad=0.1)
panel_label(ax[1], r"(b) costs, $N=6$")
Ns = np.arange(2, 21)
for g, col in ((0.26, RAMP[4]), (0.42, RAMP[2]), (0.48, RAMP[0])):
    vals = np.array([standstill(g, n, 1) for n in Ns])
    ax[2].plot(Ns, vals[:, 0], "-", color=col)
    ax[2].plot(Ns, vals[:, 1], "--", color=col)
ax[2].axhline(1, color=GRIDC, lw=0.8, zorder=0)
ax[2].axhline(0, color=GRIDC, lw=0.8, zorder=0)
ax[2].set_ylim(-3.0, 1.7)
ax[2].set_xticks([2, 5, 10, 15, 20])
ax[2].set_xlabel(r"number of traders $N$")
ax[2].set_ylabel("cost / cooperative cost")
ax[2].text(10.6, -2.2, r"$0.26$", fontsize=7.5)
ax[2].text(11.6, -0.78, r"$0.42$", fontsize=7.5)
ax[2].text(15.6, 0.42, r"$\gamma=0.48$", fontsize=7.5)
ax[2].text(8.0, 1.58, "committed", fontsize=7.5)
ax[2].text(3.0, -1.3, "lone\ndefector", fontsize=7.5)
panel_label(ax[2], "(c) one defector")
save(fig, "standstill")

# ------------------------------------------------------------------ Figure 4: regularization
def F_shift(g, d):
    return lambda x: np.where(x > 0, ((np.abs(x) + d) ** (2 - g) - d ** (2 - g)) / ((1 - g) * (2 - g))
                              - np.abs(x) * d ** (1 - g) / (1 - g), 0.0)


Fexp = lambda x: np.where(x > 0, np.abs(x) - 1 + np.exp(-np.abs(x)), 0.0)
n = 3000
t = grid(n)
mid = 0.5 * (t[1:] + t[:-1])
fig, ax = plt.subplots(1, 2, figsize=(W, 2.55), gridspec_kw={"wspace": 0.34})
th = 6.0
pth = p_theta(g0, th)
ax[0].plot(mid, mid ** (pth - 1) * (1 - mid) ** (g0 - pth) / B(pth, 1 + g0 - pth), color=INK, lw=0.9, ls=(0, (1, 1.6)),
           label="singular game", zorder=5)
for (d, e, lab), col, ls in zip(((0.0, 1e-2, r"$\delta=0$, $\varepsilon=10^{-2}$"),
                                 (0.0, 1e-4, r"$\delta=0$, $\varepsilon=10^{-4}$"),
                                 (1e-3, 1e-3, r"$\delta=\varepsilon=10^{-3}$")),
                                (RAMP[0], RAMP[2], ORANGE), ("-", "-", "--")):
    P, h = causal_matrix(F_shift(g0, d) if d > 0 else F_power(g0), t)
    m, c = solve_unit(th * P + P.T + np.diag(e / h))
    ax[0].plot(mid, m / h, color=col, ls=ls, label=lab)
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xlim(1e-5, 0.5)
ax[0].set_ylim(0.4, 1e3)
ax[0].set_xlabel(r"time $t/T$")
ax[0].set_ylabel("trading rate of the crowd schedule")
ax[0].legend(loc="upper right", fontsize=7.5)
panel_label(ax[0], r"(a) crowd schedule, $N=6$")
eps = np.logspace(-5, -1, 13)
Pp, h = causal_matrix(F_power(g0), t)
Pe, _ = causal_matrix(Fexp, t)
for th_, lab, col, ls in ((6.0, r"power, $\theta=6$", RAMP[4], "-"), (0.0, r"power, $\theta=0$", RAMP[2], "-")):
    cost = [e * np.sum(solve_unit(th_ * Pp + Pp.T + np.diag(e / h))[0] ** 2 / h) for e in eps]
    ax[1].plot(eps, cost, color=col, ls=ls, label=lab)
for th_, lab, ls in ((6.0, r"exponential, $\theta=6$", "-"), (0.0, r"exponential, $\theta=0$", "--")):
    cost = [e * np.sum(solve_unit(th_ * Pe + Pe.T + np.diag(e / h))[0] ** 2 / h) for e in eps]
    ax[1].plot(eps, cost, color=ORANGE, ls=ls, label=lab)
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"rate-cost parameter $\varepsilon$")
ax[1].set_ylabel(r"regularization cost $\varepsilon\int f^2$")
ax[1].legend(loc="lower right", fontsize=7.5)
panel_label(ax[1], r"(b) cost of the regularization, $\delta=0$")
save(fig, "regularization")
