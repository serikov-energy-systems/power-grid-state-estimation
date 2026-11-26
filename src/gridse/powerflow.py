"""AC power flow by Newton-Raphson in polar coordinates, with the complex-matrix derivatives of the injections."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .case import PQ, SLACK, Case


def injection_derivatives(ybus: sparse.csr_matrix, v: np.ndarray) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """(dS/dVa, dS/dVm) of the complex bus injections S = V conj(Ybus V)."""
    i = ybus @ v
    dv, di = sparse.diags(v), sparse.diags(i)
    dvn = sparse.diags(v / np.abs(v))
    ds_va = 1j * dv @ (di - ybus @ dv).conj()
    ds_vm = dv @ (ybus @ dvn).conj() + di.conj() @ dvn
    return ds_va.tocsr(), ds_vm.tocsr()


def branch_derivatives(case: Case, yb: sparse.csr_matrix, ends: np.ndarray, v: np.ndarray):
    """(dS/dVa, dS/dVm, S) of the branch flows S = V[end] conj(Yb V) at one end of every branch."""
    i = yb @ v
    rows = np.arange(case.m)
    c = sparse.csr_matrix((np.ones(case.m), (rows, ends)), shape=(case.m, case.n))
    dv = sparse.diags(v)
    dvn = sparse.diags(v / np.abs(v))
    vend = sparse.diags(v[ends])
    di = sparse.diags(i)
    ds_va = 1j * (di.conj() @ c @ dv - vend @ (yb @ dv).conj())
    ds_vm = vend @ (yb @ dvn).conj() + di.conj() @ c @ dvn
    return ds_va.tocsr(), ds_vm.tocsr(), v[ends] * np.conj(i)


def solve(case: Case, out: tuple[int, ...] = (), tol: float = 1e-10, max_iter: int = 30,
          flat: bool = False) -> dict:
    """Voltage magnitudes and angles; raises if Newton-Raphson does not converge."""
    ybus = case.matrices(out)[0]
    slack = np.flatnonzero(case.bus_type == SLACK)
    pq = np.flatnonzero(case.bus_type == PQ)
    pvpq = np.flatnonzero(case.bus_type != SLACK)
    vm = np.where(case.bus_type == PQ, 1.0 if flat else case.vm0, case.vm0)
    va = np.where(case.bus_type == SLACK, case.va0, case.va0[slack[0]])
    s_spec = (case.pg - case.pd) + 1j * (case.qg - case.qd)
    for it in range(max_iter + 1):
        v = vm * np.exp(1j * va)
        mis = v * np.conj(ybus @ v) - s_spec
        r = np.r_[mis.real[pvpq], mis.imag[pq]]
        norm = np.abs(r).max()
        if norm < tol:
            return {"vm": vm, "va": va, "v": v, "iterations": it, "mismatch": norm,
                    "s": v * np.conj(ybus @ v)}
        if it == max_iter or not np.isfinite(norm):
            break
        ds_va, ds_vm = injection_derivatives(ybus, v)
        j = sparse.bmat([[ds_va.real[pvpq][:, pvpq], ds_vm.real[pvpq][:, pq]],
                         [ds_va.imag[pq][:, pvpq], ds_vm.imag[pq][:, pq]]], format="csc")
        dx = spsolve(j, -r)
        va[pvpq] += dx[:len(pvpq)]
        vm[pq] += dx[len(pvpq):]
    raise RuntimeError(f"power flow did not converge (mismatch {norm:.3g})")
