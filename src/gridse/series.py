"""Eight weeks of true states and measurements, 15-minute steps, shaped by the German load.

Weeks 1-4 train, 5-6 set the thresholds, 7-8 are the test. Every bus moves with the German load and has its own
deviation (AR(1), 3%, rho 0.95): white noise would make a forecast of the state look worse than it is.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import case as cases
from . import linear, powerflow
from . import measurements as ms

STEPS, DAY, WEEK = 5376, 96, 672
TRAIN, CALIB, TEST = slice(0, 4 * WEEK), slice(4 * WEEK, 6 * WEEK), slice(6 * WEEK, 8 * WEEK)
START_MS = 1736722800000          # Monday 13 January 2025, 00:00 in Germany
DATA = Path(__file__).resolve().parents[2] / "data"


def german_load(path: Path | None = None) -> np.ndarray:
    """Load of eight weeks in MWh per quarter hour (SMARD, filter 410); downloaded once."""
    path = DATA / "smard_load_8weeks.csv" if path is None else path
    if not path.exists():
        url = "https://www.smard.de/app/chart_data/410/DE/"
        weeks = json.load(urllib.request.urlopen(url + "index_quarterhour.json", timeout=60))["timestamps"]
        rows = []
        for t in weeks:
            if START_MS <= t < START_MS + STEPS * 900_000:
                rows += json.load(urllib.request.urlopen(f"{url}410_DE_quarterhour_{t}.json", timeout=60))["series"]
        x = np.array([v for t, v in rows if START_MS <= t < START_MS + STEPS * 900_000], float)
        assert len(x) == STEPS and np.isfinite(x).all()
        np.savetxt(path, x, fmt="%.2f")
    return np.loadtxt(path)


def ar1(steps: int, n: int, sigma: float, rho: float, rng: np.random.Generator) -> np.ndarray:
    e = np.empty((steps, n))
    e[0] = sigma * rng.standard_normal(n)
    z = rng.standard_normal((steps, n)) * sigma * np.sqrt(1 - rho**2)
    for i in range(1, steps):
        e[i] = rho * e[i - 1] + z[i]
    return e


@dataclass
class Series:
    case: cases.Case
    model: ms.Model
    pmu: linear.LinearEstimator
    factor: np.ndarray          # common load factor
    each: np.ndarray            # factor of every bus
    va: np.ndarray
    vm: np.ndarray
    z: np.ndarray               # SCADA, one row per step
    zp: np.ndarray              # synchrophasors
    sigma: np.ndarray

    def loading(self, i: int, extra: float = 1.0) -> cases.Case:
        c = self.case
        return replace(c, pd=c.pd * self.each[i] * extra, qd=c.qd * self.each[i] * extra, pg=c.pg * self.factor[i] * extra)


def build(name: str, rho: float = 0.95, sigma: float = 0.03, seed: int = 0, steps: int = STEPS, load: np.ndarray | None = None) -> Series:
    file = DATA / f"series_{name}_{rho}.npz"
    c = cases.load(name)
    rng = np.random.default_rng(seed)
    kind, index = ms.full_plan(c, "thin", seed=1)
    model = ms.Model(c, kind, index)
    pmu = linear.LinearEstimator(c, linear.place(c, 1))
    q = german_load() if load is None else load
    factor = np.clip(q / q[:4 * WEEK].mean(), 0.6, 1.25)[:steps]
    each = factor[:, None] * (1 + ar1(steps, c.n, sigma, rho, rng))
    s = Series(c, model, pmu, factor, each, *(np.empty((steps, k)) for k in (c.n, c.n, len(kind), pmu.h.shape[0])), np.array([ms.SIGMA[k] for k in kind]))
    if load is None and steps == STEPS and file.exists():
        with np.load(file) as f:
            s.va, s.vm = f["va"], f["vm"]
    else:
        for i in range(steps):
            r = powerflow.solve(s.loading(i))
            s.va[i], s.vm[i] = r["va"], r["vm"]
        if load is None and steps == STEPS:
            np.savez_compressed(file, va=s.va, vm=s.vm)
    noise = np.random.default_rng([seed, 1])
    for i in range(steps):
        s.z[i] = model.values(model.state(s.va[i], s.vm[i])) + s.sigma * noise.standard_normal(len(kind))
        s.zp[i] = pmu.measure(s.vm[i] * np.exp(1j * s.va[i]), noise)
    return s
