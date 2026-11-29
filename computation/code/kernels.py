"""Kernels outside the power family, and the graded grid, for the scripts that test general kernels.

Each kernel G is given, as in game.py, by F(x) = int_0^x (x-u) G(u) du, which is all the solver needs.
"""
import numpy as np


def F_tent(A, r0):
    """G(t) = A (r0 - t)_+ : convex, decreasing, bounded, vanishes for t >= r0."""
    def F(x):
        x = np.asarray(x, float)
        xa = np.abs(x)
        inner = A * (r0 * xa**2 / 2 - xa**3 / 6)
        outer = A * (xa * r0**2 / 2 - r0**3 / 6)
        return np.where(x > 0, np.where(xa <= r0, inner, outer), 0.0)
    return F


def F_cut(g):
    """G(t) = (t^-g - 1)_+ : convex, decreasing, singular at 0, vanishes for t >= 1 (finite range)."""
    def F(x):
        x = np.asarray(x, float)
        xa = np.abs(x)
        inner = xa ** (2 - g) / ((1 - g) * (2 - g)) - xa**2 / 2
        outer = xa * (1 / (1 - g) - 1) - (1 / (2 - g) - 0.5)
        return np.where(x > 0, np.where(xa <= 1, inner, outer), 0.0)
    return F


def add(*Fs):
    """The kernel that is the sum of the given kernels."""
    return lambda x: sum(F(x) for F in Fs)


def scaled(F, s):
    """The kernel G(t/s): F_s(x) = s^2 F(x/s)."""
    return lambda x: s**2 * F(np.asarray(x, float) / s)


def grid_graded(n, T=1.0):
    """Grid on [0, T] refined toward both ends: t_j = T sin^2(pi j / 2n)."""
    j = np.arange(n + 1)
    return T * np.sin(np.pi * j / (2 * n)) ** 2
