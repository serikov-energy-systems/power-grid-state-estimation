"""A voltage stability indicator from the estimated state, and what estimation uncertainty does to it.

L-index (Kessel and Glavitsch 1986) of load bus j:

    L_j = |1 - sum_i F_ji V_i / V_j|,   F = -Y_LL^-1 Y_LG  (generator buses i)

L tends to 1 at the point of voltage collapse; a threshold below 1 raises an alarm. The indicator computed from an
estimate is uncertain: this module propagates the estimator's covariance by Monte Carlo and counts false alarms
and misses along a loading sweep.
"""

from __future__ import annotations

import numpy as np

from .case import PQ, Case


class LIndex:
    def __init__(self, case: Case, out: tuple[int, ...] = ()):
        y = case.matrices(out)[0].toarray()
        self.load = np.flatnonzero(case.bus_type == PQ)
        self.gen = np.flatnonzero(case.bus_type != PQ)
        self.f = -np.linalg.solve(y[np.ix_(self.load, self.load)], y[np.ix_(self.load, self.gen)])

    def __call__(self, v: np.ndarray) -> np.ndarray:
        """v: (..., n) complex voltages -> (..., load buses)."""
        v = np.asarray(v)
        return np.abs(1.0 - (v[..., self.gen] @ self.f.T) / v[..., self.load])

    def worst(self, v: np.ndarray) -> np.ndarray:
        return self(v).max(axis=-1)


def sample_polar(model, result: dict, cov: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Complex voltages drawn from the Gaussian approximation of a WLS estimate."""
    chol = np.linalg.cholesky(cov + 1e-15 * np.eye(len(cov)))
    x = result["x"] + rng.standard_normal((count, len(cov))) @ chol.T
    n = model.case.n
    va = np.full((count, n), model.case.va0[model.ref])
    va[:, model.angles] = x[:, :n - 1]
    return x[:, n - 1:] * np.exp(1j * va)
