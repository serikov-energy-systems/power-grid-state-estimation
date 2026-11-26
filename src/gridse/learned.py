"""A data-driven state estimator against weighted least squares.

A neural network learns the map from SCADA measurements to the voltages on simulated operating points. Unlike
WLS it needs no observability and answers in one forward pass, but it knows only the operating region it was
trained on and the network topology it saw.

Missing measurements are replaced by their training mean and flagged; the network is trained with random masks
so that it sees gaps. Gross errors are not part of its training.
"""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPRegressor

from . import measurements as ms
from . import powerflow, wls
from .case import Case


def operating_points(case: Case, count: int, rng: np.random.Generator, low: float = 0.8, high: float = 1.2,
                     local: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """(angles, magnitudes) of power flows with a common load factor in [low, high] and per-bus deviations."""
    from dataclasses import replace

    angles, mags = [], []
    while len(angles) < count:
        common = rng.uniform(low, high)
        each = common * rng.uniform(1 - local, 1 + local, case.n)
        varied = replace(case, pd=case.pd * each, qd=case.qd * each, pg=case.pg * common)
        try:
            pf = powerflow.solve(varied)
        except RuntimeError:
            continue
        angles.append(pf["va"])
        mags.append(pf["vm"])
    return np.array(angles), np.array(mags)


def measure(model: ms.Model, va: np.ndarray, vm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.array([ms.simulate(model, a, m, rng).value for a, m in zip(va, vm)])


class NetworkEstimator:
    def __init__(self, hidden: tuple[int, ...] = (256, 128), missing_share: float = 0.2, copies: int = 3,
                 seed: int = 0):
        self.hidden, self.missing_share, self.copies, self.seed = hidden, missing_share, copies, seed

    def _inputs(self, z: np.ndarray, present: np.ndarray) -> np.ndarray:
        scaled = np.where(present, (z - self.mean) / self.scale, 0.0)
        return np.hstack([scaled, present.astype(float)])

    def fit(self, z: np.ndarray, va: np.ndarray, vm: np.ndarray, ref: int) -> "NetworkEstimator":
        rng = np.random.default_rng(self.seed)
        self.mean, self.scale = z.mean(axis=0), z.std(axis=0) + 1e-9
        zz = np.vstack([z] * self.copies)
        present = rng.random(zz.shape) >= rng.uniform(0, self.missing_share, (len(zz), 1))
        present[:len(z)] = True
        self.ref = ref
        y = np.hstack([va - va[:, [ref]], vm])
        self.y_mean, self.y_scale = y.mean(axis=0), y.std(axis=0) + 1e-6
        target = np.vstack([(y - self.y_mean) / self.y_scale] * self.copies)
        self.net = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=1e-5, batch_size=128, learning_rate_init=1e-3,
                                max_iter=200, early_stopping=True, n_iter_no_change=15, random_state=self.seed)
        self.net.fit(self._inputs(zz, present), target)
        return self

    def predict(self, z: np.ndarray, present: np.ndarray, ref_angle: float) -> tuple[np.ndarray, np.ndarray]:
        y = self.net.predict(self._inputs(z, present)) * self.y_scale + self.y_mean
        n = y.shape[1] // 2
        return y[:, :n] + ref_angle, y[:, n:]


def voltage_rmse(va: np.ndarray, vm: np.ndarray, va_true: np.ndarray, vm_true: np.ndarray) -> float:
    """Root mean square error of the complex voltages."""
    d = vm * np.exp(1j * va) - vm_true * np.exp(1j * va_true)
    return float(np.sqrt(np.mean(np.abs(d) ** 2)))


def compare(case: Case, n_train: int = 6000, n_test: int = 200, seed: int = 0) -> list[dict]:
    """WLS against the network: clean data, 30% missing, one gross error, loading outside the training range."""
    rng = np.random.default_rng(seed)
    kind, index = ms.full_plan(case, "thin", seed=1)
    model = ms.Model(case, kind, index)
    va, vm = operating_points(case, n_train, rng)
    est = NetworkEstimator(seed=seed).fit(measure(model, va, vm, rng), va, vm, model.ref)
    ref_angle = case.va0[model.ref]
    rows = []
    for scenario, (low, high), missing, gross in (("clean", (0.8, 1.2), 0.0, False),
                                                  ("30% missing", (0.8, 1.2), 0.3, False),
                                                  ("one gross error", (0.8, 1.2), 0.0, True),
                                                  ("load 1.3 to 1.4, outside training", (1.3, 1.4), 0.0, False)):
        a, m = operating_points(case, n_test, rng, low, high)
        z = measure(model, a, m, rng)
        sigma = np.array([ms.SIGMA[k] for k in kind])
        present = rng.random(z.shape) >= missing
        if gross:
            col = rng.integers(0, z.shape[1], n_test)
            z[np.arange(n_test), col] += 30 * sigma[col] * rng.choice([-1, 1], n_test)
        pa, pm = est.predict(z, present, ref_angle)
        rows.append({"case": case.name, "scenario": scenario, "estimator": "network",
                     "rmse": voltage_rmse(pa, pm, a, m), "failed_share": 0.0})
        errs, failed = [], 0
        for i in range(n_test):
            data = ms.Measurements(kind[present[i]], index[present[i]], z[i][present[i]], sigma[present[i]])
            sub = ms.Model(case, data.kind, data.index)
            if missing and not wls.observable(sub):
                failed += 1
                continue
            try:
                r = wls.identify(sub, data) if gross else wls.estimate(sub, data)
            except (RuntimeError, wls.Unobservable):
                failed += 1
                continue
            errs.append(voltage_rmse(r["va"], r["vm"], a[i], m[i]) ** 2)
        rows.append({"case": case.name, "scenario": scenario,
                     "estimator": "WLS with residual test" if gross else "WLS",
                     "rmse": float(np.sqrt(np.mean(errs))) if errs else float("nan"),
                     "failed_share": failed / n_test})
    return rows
