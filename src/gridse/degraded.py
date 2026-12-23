"""Lost and late data, and the question what is wrong: communication, network model or the data themselves."""

from __future__ import annotations

import numpy as np

from .series import Series
from .wls import Unobservable

CLASSES = ("clean", "communication", "topology", "attack")


def home(s: Series) -> np.ndarray:
    """Bus at which every SCADA value is measured."""
    flow = np.isin(s.model.kind, ("pf", "qf"))
    return np.where(flow, s.case.f[np.where(flow, s.model.index, 0)], s.model.index)


def lost(s: Series, share: float, area: bool, rng: np.random.Generator) -> np.ndarray:
    """Mask of the values that arrive. area: the losses are those nearest to one bus, a failed regional link."""
    n, k = s.z.shape[1], int(round(share * s.z.shape[1]))
    if not area:
        gone = rng.choice(n, k, replace=False)
    else:
        near = np.full(s.case.n, np.inf)
        near[rng.integers(s.case.n)] = 0
        for _ in range(s.case.n):
            step = near.copy()
            np.minimum.at(step, s.case.t, near[s.case.f] + 1); np.minimum.at(step, s.case.f, near[s.case.t] + 1)
            if np.array_equal(step, near):
                break
            near = step
        gone = np.argsort(near[home(s)] + rng.random(n) * .5)[:k]
    mask = np.ones(n, bool); mask[gone] = False
    return mask


def late(s: Series, i: int, steps: int, share: float, rng: np.random.Generator) -> np.ndarray:
    """A share of the sensors reports values that are some steps old, without a time stamp."""
    z = s.z[i].copy(); col = rng.choice(len(z), int(round(share * len(z))), replace=False)
    z[col] = s.z[i - steps, col]
    return z


def pmu_without(s: Series, va: np.ndarray, vm: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Synchrophasors when line k is out: its current is zero, all others follow the true state."""
    z = s.pmu.measure(vm * np.exp(1j * va), rng)
    row = np.array([a == "i" and b == k for a, b, _ in s.pmu.labels]); row = np.r_[row, row]
    z[row] = s.pmu.sigma[row] * rng.standard_normal(row.sum())
    return z


def features(s: Series, fast, pmu, z: np.ndarray, zp: np.ndarray, present: np.ndarray | None = None) -> np.ndarray:
    """Share of missing values, log of J per degree of freedom, log of the distance to the synchrophasors per state."""
    gone = 0.0 if present is None else 1 - present.mean()
    try:
        e = fast.estimate(z, residuals=False, present=present)
    except (Unobservable, RuntimeError):
        return np.array([gone, 0.0, 0.0, 1.0])
    va, vm = s.model.voltages(e["x"])
    d = vm * np.exp(1j * va) - s.pmu.estimate(zp)
    d = np.r_[d.real, d.imag] - pmu.mean
    free = len(e["r"]) - len(e["x"])
    return np.array([gone, np.log(max(e["J"], 1e-6) / max(free, 1)), np.log(d @ pmu.p @ d / len(d)), 0.0])


def rule(f: np.ndarray, limit_j: float, limit_pmu: float) -> str:
    """Missing values: communication. Contradictions in the data: network model. Only the PMU disagree: attack."""
    if f[0] > 0:
        return "communication"
    if f[1] > limit_j:
        return "topology"
    return "attack" if f[2] > limit_pmu else "clean"
