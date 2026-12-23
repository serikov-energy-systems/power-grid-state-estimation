"""Six detectors with one interface: fit on clean training weeks, score a window of consecutive steps.

A higher score is more suspicious. Thresholds are the 99th percentile of the scores on the clean weeks 5 and 6.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

from .fastwls import Fast
from .series import DAY, Series


@dataclass
class Window:
    """What the control room sees: SCADA, synchrophasors, time and the estimates from them."""
    z: np.ndarray
    zp: np.ndarray
    step: np.ndarray                 # position in the eight weeks
    x: np.ndarray                    # state from SCADA
    J: np.ndarray
    rn: np.ndarray                   # largest normalised residual
    vp: np.ndarray                   # complex voltages from synchrophasors
    history: np.ndarray              # the two accepted states before the window


def observe(s: Series, fast: Fast, z: np.ndarray, zp: np.ndarray, first: int, history: np.ndarray) -> Window:
    e = [fast.estimate(k) for k in z]
    return Window(z, zp, np.arange(first, first + len(z)), np.array([k["x"] for k in e]), np.array([k["J"] for k in e]), np.array([k["rn"].max() for k in e]),
                  np.array([s.pmu.estimate(k) for k in zp]), history)


class Residual:
    name = "J (chi-square)"

    def fit(self, s, w): return self

    def score(self, w): return w.J


class Largest(Residual):
    name = "largest normalised residual"

    def score(self, w): return w.rn


def mahalanobis(e: np.ndarray, precision: np.ndarray, mean: np.ndarray) -> np.ndarray:
    d = e - mean
    return np.einsum("ij,jk,ik->i", d, precision, d)


class Pmu:
    """SCADA estimate against the estimate from synchrophasors."""
    name = "comparison with PMU"

    def _diff(self, w):
        va, vm = np.array([self.model.voltages(x)[0] for x in w.x]), w.x[:, self.model.case.n - 1:]
        d = vm * np.exp(1j * va) - w.vp
        return np.hstack([d.real, d.imag])

    def fit(self, s, w):
        self.model = s.model
        c = LedoitWolf().fit(self._diff(w))
        self.p, self.mean = c.precision_, c.location_
        return self

    def score(self, w): return mahalanobis(self._diff(w), self.p, self.mean)


class Persistence:
    """The state should be close to the last accepted one."""
    name = "forecast: last step"

    def forecast(self, h2, h1, step): return h1

    def fit(self, s, w):
        self._train(w)
        e = w.x[2:] - np.array([self.forecast(a, b, t) for a, b, t in zip(w.x[:-2], w.x[1:-1], w.step[2:])])
        c = LedoitWolf().fit(e)
        self.p, self.mean, self.limit = c.precision_, c.location_, np.inf
        return self

    def _train(self, w): pass

    def score(self, w):
        """After an alarm the forecast takes the place of the state, so a false state is never learned."""
        a, b, out = w.history[0], w.history[1], []
        for x, t in zip(w.x, w.step):
            f = self.forecast(a, b, t)
            out.append(float(mahalanobis((x - f)[None], self.p, self.mean)[0]))
            a, b = b, (x if out[-1] <= self.limit else f)
        return np.array(out)


class Forecast(Persistence):
    """Ridge on the last two states and the time of day in the space of ten principal components."""
    name = "forecast: ridge"

    def _inputs(self, a, b, t):
        h = 2 * np.pi * np.asarray(t) / DAY
        return np.column_stack([(a - self.m) @ self.v.T, (b - self.m) @ self.v.T, np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)])

    def _train(self, w):
        self.m = w.x.mean(0)
        self.v = np.linalg.svd(w.x - self.m, full_matrices=False)[2][:10]
        self.r = Ridge(1e-6).fit(self._inputs(w.x[:-2], w.x[1:-1], w.step[2:]), (w.x[2:] - w.x[1:-1]) @ self.v.T)

    def forecast(self, h2, h1, step):
        return h1 + self.r.predict(self._inputs(h2[None], h1[None], [step]))[0] @ self.v


class Autoencoder:
    """Reconstruction error of a small network (inputs, 64, 16, 64, outputs)."""
    name = "autoencoder"

    def __init__(self, seed: int = 0, epochs: int = 60):
        self.seed, self.epochs = seed, epochs

    def fit(self, s, w):
        import torch
        torch.manual_seed(self.seed); torch.set_num_threads(1)
        self.mean, self.sd = w.z.mean(0), w.z.std(0)
        x = torch.tensor((w.z - self.mean) / self.sd, dtype=torch.float32)
        n = x.shape[1]
        self.net = torch.nn.Sequential(torch.nn.Linear(n, 64), torch.nn.ReLU(), torch.nn.Linear(64, 16), torch.nn.ReLU(), torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, n))
        opt = torch.optim.Adam(self.net.parameters(), 1e-3)
        # the last of the four training weeks decides when to stop
        cut, best, keep, wait = len(x) * 3 // 4, np.inf, None, 0
        for _ in range(self.epochs):
            for i in torch.randperm(cut).split(64):
                opt.zero_grad(); ((self.net(x[i]) - x[i]) ** 2).mean().backward(); opt.step()
            with torch.no_grad():
                v = float(((self.net(x[cut:]) - x[cut:]) ** 2).mean())
            if v < best:
                best, keep, wait = v, {k: q.clone() for k, q in self.net.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 8:
                    break
        self.net.load_state_dict(keep)
        return self

    def score(self, w):
        import torch
        x = torch.tensor((w.z - self.mean) / self.sd, dtype=torch.float32)
        with torch.no_grad():
            return ((self.net(x) - x) ** 2).mean(1).double().numpy()


class Bank:
    """All detectors, their thresholds and the combination by the smallest p-value."""

    def __init__(self, s: Series, train: Window, calib: Window, seed: int = 0, network: bool = True, level: float = 0.99):
        self.parts = [Residual(), Largest(), Pmu(), Persistence(), Forecast()] + ([Autoencoder(seed)] if network else [])
        self.cal, self.limit = {}, {}
        for d in self.parts:
            d.fit(s, train)
            q = d.score(calib)
            if isinstance(d, Persistence):       # its limit acts back on the scores: settle in two passes
                for _ in range(2):
                    d.limit = float(np.quantile(q, level)); q = d.score(calib)
            self.cal[d.name], self.limit[d.name] = np.sort(q), float(np.quantile(q, level))
        self.used = [d.name for d in self.parts if d.name != Persistence.name]
        self.limit["combined"] = 0.0
        self.limit["combined"] = float(np.quantile(self.combine({d.name: d.score(calib) for d in self.parts}), level))

    def p(self, name: str, q: np.ndarray) -> np.ndarray:
        """Rank among the clean scores; beyond the 95th percentile an exponential tail, so that no value is 'impossible'."""
        c = self.cal[name]
        k = np.quantile(c, .95)
        body = 1 - np.searchsorted(c, q) / (len(c) + 1)
        with np.errstate(under="ignore"):
            return np.where(q > k, .05 * np.exp(-np.minimum((q - k) / (c[c > k] - k).mean(), 600)), body)

    def combine(self, scores: dict) -> np.ndarray:
        return -np.log(np.min([self.p(k, scores[k]) for k in self.used], axis=0))

    def alarms(self, w: Window) -> dict[str, np.ndarray]:
        q = {d.name: d.score(w) for d in self.parts}
        q["combined"] = self.combine(q)
        return {k: v > self.limit[k] for k, v in q.items()}
