"""Measurement sets and their model h(x) with the Jacobian.

SCADA: voltage magnitudes, active and reactive bus injections and branch flows (either end).
PMU: complex bus voltages and branch currents (see gridse.linear).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import sparse

from .case import Case
from .powerflow import branch_derivatives, injection_derivatives

VM, PINJ, QINJ, PF, QF, PT, QT = "vm", "pinj", "qinj", "pf", "qf", "pt", "qt"
SIGMA = {VM: 0.004, PINJ: 0.01, QINJ: 0.01, PF: 0.008, QF: 0.008, PT: 0.008, QT: 0.008}   # per unit


@dataclass(frozen=True)
class Measurements:
    kind: np.ndarray             # one of the names above per row
    index: np.ndarray            # bus (vm, pinj, qinj) or branch (flows)
    value: np.ndarray
    sigma: np.ndarray

    def __len__(self) -> int:
        return len(self.kind)

    def subset(self, keep: np.ndarray) -> "Measurements":
        return replace(self, kind=self.kind[keep], index=self.index[keep], value=self.value[keep],
                       sigma=self.sigma[keep])


def full_plan(case: Case, redundancy: str = "full", seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(kind, index) of a measurement plan: voltage magnitude and injections at every bus and flows at the from end
    of every branch ('full'), plus to-end flows ('double'); 'thin' keeps a random 75% of the injections and flows."""
    rng = np.random.default_rng(seed)
    kinds, idx = [], []
    for k in (VM, PINJ, QINJ):
        kinds += [k] * case.n
        idx += list(range(case.n))
    ends = (PF, QF, PT, QT) if redundancy == "double" else (PF, QF)
    for k in ends:
        kinds += [k] * case.m
        idx += list(range(case.m))
    kind, index = np.array(kinds), np.array(idx)
    if redundancy == "thin":
        keep = (kind == VM) | (rng.random(len(kind)) < 0.75)
        kind, index = kind[keep], index[keep]
    return kind, index


class Model:
    """h(x) and its Jacobian for a plan, with the state x = (angles of all buses but the reference, magnitudes)."""

    def __init__(self, case: Case, kind: np.ndarray, index: np.ndarray, out: tuple[int, ...] = ()):
        self.case, self.kind, self.index = case, kind, index
        self.ybus, self.yf, self.yt = case.matrices(out)
        self.ref = int(np.flatnonzero(case.bus_type == 3)[0])
        self.angles = np.delete(np.arange(case.n), self.ref)

    def state(self, va: np.ndarray, vm: np.ndarray) -> np.ndarray:
        return np.r_[va[self.angles], vm]

    def voltages(self, x: np.ndarray, ref_angle: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        n = self.case.n
        va = np.full(n, self.case.va0[self.ref] if ref_angle is None else ref_angle)
        va[self.angles] = x[:n - 1]
        return va, x[n - 1:]

    def values(self, x: np.ndarray) -> np.ndarray:
        """h(x) without the Jacobian."""
        va, vm = self.voltages(x)
        v = vm * np.exp(1j * va)
        s = v * np.conj(self.ybus @ v)
        sf = v[self.case.f] * np.conj(self.yf @ v)
        st = v[self.case.t] * np.conj(self.yt @ v)
        table = {VM: vm, PINJ: s.real, QINJ: s.imag, PF: sf.real, QF: sf.imag, PT: st.real, QT: st.imag}
        h = np.empty(len(self.kind))
        for name, value in table.items():
            where = self.kind == name
            h[where] = value[self.index[where]]
        return h

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, sparse.csr_matrix]:
        n, case = self.case.n, self.case
        va, vm = self.voltages(x)
        v = vm * np.exp(1j * va)
        s = v * np.conj(self.ybus @ v)
        dsa, dsm = injection_derivatives(self.ybus, v)
        fa, fm, sf = branch_derivatives(case, self.yf, case.f, v)
        ta, tm, st = branch_derivatives(case, self.yt, case.t, v)
        eye, zero = np.eye(n), np.zeros((n, n))
        blocks = {VM: (vm, zero, eye), PINJ: (s.real, dsa.real, dsm.real), QINJ: (s.imag, dsa.imag, dsm.imag),
                  PF: (sf.real, fa.real, fm.real), QF: (sf.imag, fa.imag, fm.imag),
                  PT: (st.real, ta.real, tm.real), QT: (st.imag, ta.imag, tm.imag)}
        h = np.empty(len(self.kind))
        jac = np.empty((len(self.kind), 2 * n - 1))
        for name, (value, d_a, d_m) in blocks.items():
            where = np.flatnonzero(self.kind == name)
            if not len(where):
                continue
            i = self.index[where]
            h[where] = value[i]
            a = d_a.toarray() if sparse.issparse(d_a) else d_a
            m = d_m.toarray() if sparse.issparse(d_m) else d_m
            jac[where, :n - 1] = a[np.ix_(i, self.angles)]
            jac[where, n - 1:] = m[i]
        return h, sparse.csr_matrix(jac)


def simulate(model: Model, va: np.ndarray, vm: np.ndarray, rng: np.random.Generator,
             scale: float = 1.0) -> Measurements:
    """Measurements of a true state with independent Gaussian errors (standard deviations SIGMA x scale)."""
    h = model.values(model.state(va, vm))
    sigma = np.array([SIGMA[k] for k in model.kind]) * scale
    return Measurements(model.kind.copy(), model.index.copy(), h + sigma * rng.standard_normal(len(h)), sigma)
