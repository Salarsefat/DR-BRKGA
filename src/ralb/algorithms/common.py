"""Shared building blocks for the population-based algorithms."""
from __future__ import annotations

import numpy as np


def floor_decode(X: np.ndarray, m: int) -> np.ndarray:
    """Continuous positions in [0, m) -> VM indices (the usual discretisation)."""
    A = np.floor(X).astype(np.int32)
    np.clip(A, 0, m - 1, out=A)
    return A


class Leaders:
    """Alpha, beta and delta wolves, updated as in Mirjalili et al. (2014)."""

    def __init__(self, dim: int):
        self.pos = np.zeros((3, dim))
        self.fit = np.full(3, np.inf)

    @property
    def fa(self) -> float:
        return float(self.fit[0])

    def update(self, X: np.ndarray, F: np.ndarray):
        for x, f in zip(X, F):
            if not np.isfinite(f):
                continue
            if f < self.fit[0]:
                self.pos[2], self.fit[2] = self.pos[1], self.fit[1]
                self.pos[1], self.fit[1] = self.pos[0], self.fit[0]
                self.pos[0], self.fit[0] = x, f
            elif f < self.fit[1]:
                self.pos[2], self.fit[2] = self.pos[1], self.fit[1]
                self.pos[1], self.fit[1] = x, f
            elif f < self.fit[2]:
                self.pos[2], self.fit[2] = x, f
        # copies so later in-place edits of X do not alias the leaders
        self.pos = self.pos.copy()

    def fill_missing(self):
        """Before three distinct wolves exist, reuse the best one."""
        for k in (1, 2):
            if not np.isfinite(self.fit[k]):
                self.pos[k] = self.pos[k - 1]
                self.fit[k] = self.fit[k - 1]


def gwo_step(X: np.ndarray, L: np.ndarray, a: float, rng: np.random.Generator,
             c_fixed: float | None = None) -> np.ndarray:
    """One GWO position update (Eqs. 12-20 of the reference / Mirjalili et al. 2014)."""
    P, d = X.shape
    acc = np.zeros_like(X)
    for k in range(3):
        r1 = rng.random((P, d))
        A = 2.0 * a * r1 - a
        if c_fixed is None:
            C = 2.0 * rng.random((P, d))
        else:
            C = c_fixed
        D = np.abs(C * L[k] - X)
        acc += L[k] - A * D
    return acc / 3.0
