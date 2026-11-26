"""IEEE test cases as plain arrays: bus data, branch admittances and the network matrices.

The data come from pandapower's case14 and case118 (converted once to MATPOWER-style arrays); every matrix is
built here, and the power flow of this package is checked against pandapower in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

SLACK, PV, PQ = 3, 2, 1


@dataclass(frozen=True)
class Case:
    name: str
    base_mva: float
    bus_type: np.ndarray          # 1 PQ, 2 PV, 3 slack
    pd: np.ndarray                # load, per unit
    qd: np.ndarray
    gs: np.ndarray                # shunt, per unit
    bs: np.ndarray
    vm0: np.ndarray               # voltage set points / published solution
    va0: np.ndarray               # rad
    pg: np.ndarray                # scheduled generation per bus, per unit
    qg: np.ndarray
    f: np.ndarray                 # from bus of each branch
    t: np.ndarray
    ys: np.ndarray                # series admittance
    bc: np.ndarray                # total line charging susceptance
    gc: np.ndarray                # total branch shunt conductance (transformer core losses)
    tap: np.ndarray               # complex off-nominal tap at the from end

    @property
    def n(self) -> int:
        return len(self.bus_type)

    @property
    def m(self) -> int:
        return len(self.f)

    def matrices(self, out: tuple[int, ...] = ()) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
        """(Ybus, Yf, Yt): bus admittance matrix and the branch current matrices; branches in `out` are removed."""
        on = np.ones(self.m, bool)
        on[list(out)] = False
        ys = np.where(on, self.ys, 0)
        shunt = np.where(on, self.gc + 1j * self.bc, 0)
        ytt = ys + 0.5 * shunt
        yff = ytt / (self.tap * np.conj(self.tap))
        yft = -ys / np.conj(self.tap)
        ytf = -ys / self.tap
        rows = np.arange(self.m)
        shape = (self.m, self.n)
        yf = sparse.csr_matrix((np.r_[yff, yft], (np.r_[rows, rows], np.r_[self.f, self.t])), shape=shape)
        yt = sparse.csr_matrix((np.r_[ytf, ytt], (np.r_[rows, rows], np.r_[self.f, self.t])), shape=shape)
        cf = sparse.csr_matrix((np.ones(self.m), (rows, self.f)), shape=shape)
        ct = sparse.csr_matrix((np.ones(self.m), (rows, self.t)), shape=shape)
        ybus = cf.T @ yf + ct.T @ yt + sparse.diags(self.gs + 1j * self.bs)
        return ybus.tocsr(), yf, yt

    def scaled(self, factor: float) -> "Case":
        """All loads and scheduled generation multiplied by a factor (loading studies)."""
        from dataclasses import replace

        return replace(self, pd=self.pd * factor, qd=self.qd * factor, pg=self.pg * factor)


def load(name: str) -> Case:
    """name: 'case14' or 'case118'."""
    import pandapower as pp
    import pandapower.networks as pn
    from pandapower.pypower import idx_brch

    net = getattr(pn, name)()
    pp.runpp(net, numba=False)
    ppc = net._ppc
    bus, br, gen = ppc["bus"].real, ppc["branch"], ppc["gen"].real
    base = float(ppc["baseMVA"])
    order = np.argsort(bus[:, 0])
    bus = bus[order]
    n = len(bus)
    pg, qg = np.zeros(n), np.zeros(n)
    vset = bus[:, 7].copy()
    for g in gen[gen[:, 7] > 0]:
        i = int(g[0])
        pg[i] += g[1] / base
        qg[i] += g[2] / base
        vset[i] = g[5]
    br = br[br[:, 10].real > 0]
    ratio = br[:, 8].real.copy()
    ratio[ratio == 0] = 1.0
    return Case(name=name, base_mva=base, bus_type=bus[:, 1].astype(int), pd=bus[:, 2] / base, qd=bus[:, 3] / base,
                gs=bus[:, 4] / base, bs=bus[:, 5] / base, vm0=vset, va0=np.deg2rad(bus[:, 8]), pg=pg, qg=qg,
                f=br[:, 0].real.astype(int), t=br[:, 1].real.astype(int),
                ys=1.0 / (br[:, 2] + 1j * br[:, 3]), bc=br[:, 4].real,
                gc=br[:, idx_brch.BR_G].real,
                tap=ratio * np.exp(1j * np.deg2rad(br[:, 9].real)))
