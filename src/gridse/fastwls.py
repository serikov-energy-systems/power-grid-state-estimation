"""The estimator of gridse.wls with dense matrices and a warm start, for many thousand estimates of one network.

Same equations and the same solution (tested to 1e-7), about ten times faster on the 118-bus case.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from . import measurements as ms
from .wls import Unobservable


class Fast:
    def __init__(self, model: ms.Model, sigma: np.ndarray, start: np.ndarray):
        self.m, self.sigma, self.start = model, sigma, start
        c = model.case
        self.y, self.yf = model.ybus.toarray(), model.yf.toarray()
        self.f, self.n = c.f, c.n
        if np.isin(model.kind, [ms.PT, ms.QT]).any():
            raise ValueError("flows at the to end are not supported here")
        self.rows = {k: np.flatnonzero(model.kind == k) for k in (ms.VM, ms.PINJ, ms.QINJ, ms.PF, ms.QF)}

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        va, vm = self.m.voltages(x)
        u = np.exp(1j * va)
        v, n = vm * u, self.n
        i, jf = self.y @ v, self.yf @ v
        yv, yu = self.y * v, self.y * u
        sa = -1j * v[:, None] * yv.conj()
        sa[np.arange(n), np.arange(n)] += 1j * v * i.conj()
        sm = v[:, None] * yu.conj()
        sm[np.arange(n), np.arange(n)] += i.conj() * u
        ve, k = v[self.f], np.arange(len(self.f))
        fa = -1j * ve[:, None] * (self.yf * v).conj()
        fa[k, self.f] += 1j * ve * jf.conj()
        fm = ve[:, None] * (self.yf * u).conj()
        fm[k, self.f] += jf.conj() * u[self.f]
        s, sf, a = v * i.conj(), ve * jf.conj(), self.m.angles
        h, jac = np.empty(len(self.sigma)), np.zeros((len(self.sigma), 2 * n - 1))
        for name, value, da, dm in ((ms.VM, vm, None, None), (ms.PINJ, s.real, sa.real, sm.real), (ms.QINJ, s.imag, sa.imag, sm.imag), (ms.PF, sf.real, fa.real, fm.real), (ms.QF, sf.imag, fa.imag, fm.imag)):
            w = self.rows[name]
            j = self.m.index[w]
            h[w] = value[j]
            if da is None:
                jac[w, n - 1 + j] = 1.0
            else:
                jac[w, :n - 1], jac[w, n - 1:] = da[j][:, a], dm[j]
        return h, jac

    def estimate(self, z: np.ndarray, x: np.ndarray | None = None, tol: float = 1e-7, max_iter: int = 30, residuals: bool = True, present: np.ndarray | None = None) -> dict:
        """present: mask of the values that arrived. Raises Unobservable when they do not fix the state."""
        w = slice(None) if present is None else np.flatnonzero(present)
        sigma = self.sigma[w]
        x, first = (self.start if x is None else x).copy(), True
        for _ in range(max_iter):
            h, jac = self.evaluate(x)
            h, a = h[w], jac[w] / sigma[:, None]
            if present is not None and first:
                if len(h) < a.shape[1] or np.linalg.matrix_rank(a, tol=1e-6 * np.linalg.norm(a, 2)) < a.shape[1]:
                    raise Unobservable("the remaining measurements do not fix the state")
                first = False
            try:
                g = cho_factor(a.T @ a, lower=True, check_finite=False)
            except np.linalg.LinAlgError as err:
                raise Unobservable("the measurements fix the state too weakly for the normal equations") from err
            dx = cho_solve(g, a.T @ ((z[w] - h) / sigma), check_finite=False)
            x += dx
            if np.abs(dx).max() < tol:
                r = (z[w] - self.m.values(x)[w]) / sigma
                out = {"x": x, "r": r, "J": float(r @ r)}
                if residuals:
                    omega = 1 - (solve_triangular(g[0], a.T, lower=True, check_finite=False) ** 2).sum(0)
                    out["rn"] = np.where(omega > 1e-4, np.abs(r) / np.sqrt(np.maximum(omega, 1e-12)), 0.0)
                return out
        raise RuntimeError("no convergence")
