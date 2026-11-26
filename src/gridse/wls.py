"""Weighted least squares state estimation (Gauss-Newton), observability, and bad data detection.

Bad data: the chi-square test on the weighted residual sum J detects that something is wrong; the largest
normalised residual r_N = |r_i| / sqrt(Omega_ii), Omega = R - H G^-1 H^T, identifies a measurement, which is
removed and the estimate repeated until no residual exceeds the threshold. A measurement with Omega_ii = 0
(critical) cannot be checked: its error stays invisible. A least absolute value (LAV) estimator, solved as a
sequence of linear programmes, is the robust alternative.
"""

from __future__ import annotations

import highspy
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.stats import chi2, norm

from .measurements import Measurements, Model

CRITICAL = 1e-8


class Unobservable(RuntimeError):
    pass


def observable(model: Model, x: np.ndarray | None = None) -> bool:
    """Numerical observability: the Jacobian at a flat start has full column rank."""
    x = flat(model) if x is None else x
    h = model.evaluate(x)[1].toarray()
    return np.linalg.matrix_rank(h) == h.shape[1]


def flat(model: Model) -> np.ndarray:
    n = model.case.n
    return np.r_[np.full(n - 1, model.case.va0[model.ref]), np.ones(n)]


def estimate(model: Model, z: Measurements, tol: float = 1e-7, max_iter: int = 60) -> dict:
    """x minimising sum ((z - h(x)) / sigma)^2."""
    x = flat(model)
    w = 1.0 / z.sigma ** 2
    for it in range(1, max_iter + 1):
        h, jac = model.evaluate(x)
        r = z.value - h
        g = (jac.T @ sparse.diags(w) @ jac).tocsc()
        try:
            dx = splu(g).solve(jac.T @ (w * r))
        except RuntimeError as err:
            raise Unobservable(str(err)) from err
        if not np.isfinite(dx).all():
            raise Unobservable("gain matrix is singular")
        x = x + dx
        if np.abs(dx).max() < tol:
            h, jac = model.evaluate(x)
            r = z.value - h
            va, vm = model.voltages(x)
            return {"x": x, "va": va, "vm": vm, "residual": r, "J": float(np.sum(w * r ** 2)), "jacobian": jac,
                    "iterations": it, "dof": len(z) - len(x)}
    raise RuntimeError("state estimation did not converge")


def covariance(result: dict, z: Measurements) -> np.ndarray:
    """Covariance of the estimated state, G^-1."""
    jac = result["jacobian"]
    g = (jac.T @ sparse.diags(1.0 / z.sigma ** 2) @ jac).toarray()
    return np.linalg.inv(g)


def normalised_residuals(result: dict, z: Measurements) -> np.ndarray:
    jac = result["jacobian"].toarray()
    cov = covariance(result, z)
    omega = z.sigma ** 2 - np.einsum("ij,jk,ik->i", jac, cov, jac)
    with np.errstate(invalid="ignore", divide="ignore"):
        rn = np.abs(result["residual"]) / np.sqrt(np.maximum(omega, 0))
    rn[omega < CRITICAL * z.sigma ** 2 * 1e4] = 0.0
    return rn


def detect(result: dict, alpha: float = 0.01) -> bool:
    """Chi-square test of J against its degrees of freedom."""
    return bool(result["J"] > chi2.ppf(1 - alpha, result["dof"]))


def bonferroni_threshold(count: int, alpha: float = 0.01) -> float:
    """Threshold for the largest of `count` normalised residuals at family-wise error rate alpha. The classical
    value 3.0 flags several good measurements in a set of several hundred."""
    return float(norm.ppf(1 - alpha / (2 * count)))


def identify(model: Model, z: Measurements, threshold: float | None = None, max_removals: int = 10) -> dict:
    """Estimate, remove the measurement with the largest normalised residual above the threshold, repeat.
    `removed` holds positions in the original measurement set."""
    threshold = bonferroni_threshold(len(z)) if threshold is None else threshold
    keep = np.arange(len(z))
    removed: list[int] = []
    while True:
        sub = z.subset(keep)
        m = Model(model.case, sub.kind, sub.index)
        m.ybus, m.yf, m.yt = model.ybus, model.yf, model.yt
        res = estimate(m, sub)
        rn = normalised_residuals(res, sub)
        worst = int(np.argmax(rn))
        if rn[worst] <= threshold or len(removed) >= max_removals:
            res["removed"] = removed
            res["max_normalised_residual"] = float(rn[worst])
            return res
        removed.append(int(keep[worst]))
        keep = np.delete(keep, worst)


def _lp(c, a, b, lo, hi) -> np.ndarray:
    """min c x with a x = b and bounds, by HiGHS directly."""
    a = a.tocsc()
    lp = highspy.HighsLp()
    lp.num_row_, lp.num_col_ = a.shape
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = c, lo, hi
    lp.row_lower_, lp.row_upper_ = b, b
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = a.indptr, a.indices, a.data
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.passModel(lp)
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
    return np.array(h.getSolution().col_value)


def lav(model: Model, z: Measurements, tol: float = 1e-6, max_iter: int = 30, step: float = 0.2) -> dict:
    """Least absolute value estimate: iterate min sum |r - H dx| / sigma as a linear programme with a trust region."""
    x = flat(model)
    m, n = len(z), len(x)
    w = 1.0 / z.sigma
    for it in range(1, max_iter + 1):
        h, jac = model.evaluate(x)
        r = z.value - h
        a = sparse.hstack([jac, sparse.identity(m), -sparse.identity(m)], format="csc")
        c = np.r_[np.zeros(n), w, w]
        lo = np.r_[np.full(n, -step), np.zeros(2 * m)]
        hi = np.r_[np.full(n, step), np.full(2 * m, highspy.kHighsInf)]
        dx = _lp(c, a, r, lo, hi)[:n]
        x = x + dx
        if np.abs(dx).max() < tol:
            break
        if np.abs(dx).max() < step / 2:
            step = max(step / 2, 1e-3)
    va, vm = model.voltages(x)
    return {"x": x, "va": va, "vm": vm, "residual": z.value - model.evaluate(x)[0], "iterations": it}
