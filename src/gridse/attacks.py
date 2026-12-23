"""Corrupted measurements. Every function returns new SCADA values (one row per step) and a mask of changed values.

The coordinated attacker knows the network and all SCADA values and works with an own estimate of the state, not
with the truth. Synchrophasors are out of reach unless a share of them is captured.
"""

from __future__ import annotations

import numpy as np

from .series import DAY, Series


def gross(z: np.ndarray, sigma: np.ndarray, k: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One value per step is off by k standard deviations."""
    out, col = z.copy(), rng.integers(0, z.shape[1], len(z))
    out[np.arange(len(z)), col] += k * sigma[col] * rng.choice([-1, 1], len(z))
    return out, out != z


def group(s: Series, rng: np.random.Generator) -> np.ndarray:
    """A bus and its neighbours, without the reference bus."""
    c = s.case
    b = rng.choice(np.delete(np.arange(c.n), s.model.ref))
    g = np.unique(np.r_[b, c.t[c.f == b], c.f[c.t == b]])
    return g[g != s.model.ref]


def coordinated(s: Series, z: np.ndarray, estimates: list[np.ndarray], buses: np.ndarray, degrees: float, slow: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """z' = z + h(x + c) - h(x): the angles of a group of buses appear shifted. Also returns the shifted states.
    slow: the shift grows from zero to its full size over the window."""
    c = np.zeros(len(estimates[0]))
    c[np.searchsorted(s.model.angles, buses)] = np.deg2rad(degrees)
    size = np.linspace(1 / len(z), 1, len(z)) if slow else np.ones(len(z))
    add = np.array([s.model.values(x + c * k) - s.model.values(x) for x, k in zip(estimates, size)])
    return z + add, np.abs(add) > 1e-9, np.array(estimates) + c * size[:, None]


def captured(s: Series, zp: np.ndarray, before: np.ndarray, after: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """A share of the PMUs reports values that fit the false state."""
    units = np.unique([p for *_, p in s.pmu.labels])
    bad = rng.choice(units, int(round(share * len(units))), replace=False)
    row = np.isin([p for *_, p in s.pmu.labels], bad)
    row = np.r_[row, row]
    def rect(x):
        va, vm = s.model.voltages(x)
        v = vm * np.exp(1j * va)
        return s.pmu.h @ np.r_[v.real, v.imag]
    add = np.array([rect(b) - rect(a) for a, b in zip(before, after)])
    return zp + add * row


def replay(s: Series, t0: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """SCADA values of the same hours one day earlier."""
    now = s.z[t0:t0 + steps]
    out = s.z[t0 - DAY:t0 - DAY + steps].copy()
    return out, out != now


def frozen(s: Series, t0: int, steps: int, share: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A share of the sensors keeps its last value."""
    col = rng.choice(s.z.shape[1], max(1, int(round(share * s.z.shape[1]))), replace=False)
    out = s.z[t0:t0 + steps].copy()
    out[:, col] = s.z[t0 - 1, col]
    mask = np.zeros(out.shape, bool); mask[:, col] = True
    return out, mask
