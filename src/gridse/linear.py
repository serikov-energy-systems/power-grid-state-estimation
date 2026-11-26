"""Linear state estimation from synchrophasors (PMU) and optimal PMU placement.

A PMU at a bus measures the complex voltage of that bus and the currents of all branches incident to it. With
the state in rectangular coordinates the model z = H x + e is linear, so one weighted least squares solve gives
the estimate; the gain matrix depends on the placement only, not on the operating point.

Placement: the smallest number of PMUs such that every bus is observed at least `cover` times (its own PMU or a
neighbour's), a binary linear programme. cover=2 keeps every bus observable after the loss of any one PMU.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.linalg import splu

from .case import Case

SIGMA_V = 0.002        # per unit, each rectangular component
SIGMA_I = 0.004


def adjacency(case: Case, out: tuple[int, ...] = ()) -> np.ndarray:
    a = np.eye(case.n)
    for k, (i, j) in enumerate(zip(case.f, case.t)):
        if k not in out:
            a[i, j] = a[j, i] = 1.0
    return a


def place(case: Case, cover: int = 1) -> np.ndarray:
    """Buses of a minimum PMU set observing every bus at least `cover` times (a bus with one neighbour can be
    covered at most twice, which the constraint respects)."""
    a = adjacency(case)
    need = np.minimum(cover, a.sum(axis=1))
    res = milp(np.ones(case.n), integrality=np.ones(case.n), bounds=Bounds(0, 1),
               constraints=LinearConstraint(a, need, np.inf))
    if res.status != 0:
        raise RuntimeError(res.message)
    return np.flatnonzero(res.x > 0.5)


def model(case: Case, pmu_buses: np.ndarray, out: tuple[int, ...] = ()):
    """(H, sigma, labels) with the state (Re V, Im V); labels: ('v', bus, pmu) or ('i', branch, pmu)."""
    _, yf, yt = case.matrices(out)
    rows, labels = [], []
    for b in pmu_buses:
        unit = sparse.csr_matrix(([1.0], ([0], [b])), shape=(1, case.n))
        rows.append(unit.astype(complex))
        labels.append(("v", int(b), int(b)))
        for k in range(case.m):
            if k in out:
                continue
            if case.f[k] == b:
                rows.append(yf[k])
                labels.append(("i", k, int(b)))
            elif case.t[k] == b:
                rows.append(yt[k])
                labels.append(("i", k, int(b)))
    c = sparse.vstack(rows, format="csr")
    h = sparse.bmat([[c.real, -c.imag], [c.imag, c.real]], format="csr")
    sig = np.array([SIGMA_V if lab[0] == "v" else SIGMA_I for lab in labels])
    return h, np.r_[sig, sig], labels


class LinearEstimator:
    """Factorises the gain matrix once; each snapshot is then one back-substitution."""

    def __init__(self, case: Case, pmu_buses: np.ndarray, out: tuple[int, ...] = ()):
        self.case = case
        self.h, self.sigma, self.labels = model(case, pmu_buses, out)
        g = (self.h.T @ sparse.diags(1.0 / self.sigma ** 2) @ self.h).tocsc()
        if np.linalg.matrix_rank(self.h.toarray()) < 2 * case.n:
            raise RuntimeError("not observable with this placement")
        self.lu = splu(g)

    def measure(self, v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = np.r_[v.real, v.imag]
        return self.h @ x + self.sigma * rng.standard_normal(len(self.sigma))

    def estimate(self, z: np.ndarray) -> np.ndarray:
        x = self.lu.solve(self.h.T @ (z / self.sigma ** 2))
        return x[:self.case.n] + 1j * x[self.case.n:]

    def covariance(self) -> np.ndarray:
        return self.lu.solve(np.eye(2 * self.case.n))
