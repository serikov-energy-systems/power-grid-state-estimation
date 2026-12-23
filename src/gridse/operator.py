"""An operator who acts when a line looks overloaded, and an attacker who hides the overload.

Test networks have no usable line limits. Assumed limit: 1.05 times the 99.5th percentile of the flow in the training
weeks, at least 0.1 p.u.
"""

from __future__ import annotations

import numpy as np

from .series import DAY, TEST, TRAIN, Series


def flows(s: Series, v: np.ndarray) -> np.ndarray:
    """Active power at the from end of every line, p.u."""
    return np.real(v[..., s.case.f] * np.conj(v @ s.model.yf.T.toarray()))


def limits(s: Series) -> np.ndarray:
    p = np.abs(flows(s, s.vm[TRAIN] * np.exp(1j * s.va[TRAIN])))
    return np.maximum(1.05 * np.quantile(p, .995, axis=0), 0.1)


def monitored(s: Series, fast, limit: np.ndarray, share: float = 0.02) -> np.ndarray:
    """Limits of the lines whose flow is estimated well enough to act on: error in the training weeks (every 8th step)
    below 2% of the limit. All other lines get an infinite limit."""
    i = np.arange(TRAIN.start, TRAIN.stop, 8)
    v = np.array([vm * np.exp(1j * va) for va, vm in (s.model.voltages(fast.estimate(s.z[k], residuals=False)["x"]) for k in i)])
    error = (flows(s, v) - flows(s, s.vm[i] * np.exp(1j * s.va[i]))).std(0)
    return np.where(error < share * limit, limit, np.inf)


def windows(rng: np.random.Generator, count: int = 12, length: int = 24) -> np.ndarray:
    """Starts of windows with higher load, at most one in each half day of the test weeks."""
    half = DAY // 2
    slots = rng.choice(np.arange(1, 28), count, replace=False)
    return np.sort(TEST.start + slots * half + rng.integers(0, half - length, count))


def extra_load(starts: np.ndarray, length: int = 24, size: float = 0.1, ramp: int = 4) -> np.ndarray:
    """Load factor of every test step: 1.1 in the windows, with a ramp of one hour at both ends."""
    f = np.ones(TEST.stop - TEST.start)
    shape = np.minimum(1, np.minimum(np.arange(1, length + 1), np.arange(length, 0, -1)) / ramp)
    for a in starts:
        f[a - TEST.start:a - TEST.start + length] += size * shape
    return f


def hide(s: Series, x: np.ndarray, limit: np.ndarray, target: float = 0.95) -> np.ndarray:
    """Change c of the angles that makes the most loaded line look like 95% of its limit; zero if none is above it."""
    c, m, n = np.zeros(len(x)), s.model, s.case.n
    def look(y):
        va, vm = m.voltages(y)
        return flows(s, vm * np.exp(1j * va))
    p = look(x); k = int(np.argmax(np.abs(p) / limit))
    if abs(p[k]) <= limit[k]:
        return c
    f, t = s.case.f[k], s.case.t[k]
    # the end with fewer neighbours is moved, never the reference bus
    end = min((b for b in (f, t) if b != m.ref), key=lambda b: ((s.case.f == b) | (s.case.t == b)).sum())
    unit = np.zeros(len(x)); unit[np.searchsorted(m.angles, end)] = 1
    goal, a, b = np.sign(p[k]) * target * limit[k], 0.0, 1e-3
    fa, fb = p[k] - goal, look(x + b * unit)[k] - goal
    for _ in range(20):
        if abs(fb) < 1e-9 or fb == fa:
            break
        a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
        fb = look(x + b * unit)[k] - goal
    return b * unit


def judge(true: np.ndarray, seen: np.ndarray, limit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per step: a real overload stays unseen; a line is relieved without need."""
    real, act = np.abs(true) > limit, np.abs(seen) > limit
    return (real & ~act).any(-1), (act & ~real).any(-1)
