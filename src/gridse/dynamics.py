"""Electromechanical dynamics: classical multi-machine model as an ODE (reduced network) and as a DAE.

Each generator is a constant voltage E behind a transient reactance with the swing equation

    d delta / dt = w_s (w - 1),      2 H dw/dt = Pm - Pe - D (w - 1)

Loads are constant impedances at the pre-fault voltage, optionally with a constant-power share, which keeps the
network equations nonlinear and the model a differential-algebraic system. Faults are three-phase faults at a bus
(a large shunt conductance) cleared by tripping a branch.

Integrators: explicit Runge-Kutta 4 and the implicit trapezoidal rule; for the DAE the trapezoidal rule solves the
differential and the network equations of a step together (simultaneous Newton), the explicit method solves the
network at every stage (partitioned). Machine data are assumed values (the test cases contain none).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .case import PQ, Case

W_S = 2 * np.pi * 50.0
FAULT = 1e4                      # per unit conductance of a three-phase fault


@dataclass(frozen=True)
class Machines:
    bus: np.ndarray
    h: np.ndarray                # inertia constants, s
    d: np.ndarray                # damping, per unit
    x: np.ndarray                # transient reactance, per unit
    e: np.ndarray                # internal voltage magnitude
    delta0: np.ndarray
    pm: np.ndarray

    @property
    def n(self) -> int:
        return len(self.bus)


def machines(case: Case, pf: dict, h_large: float = 6.0, h_small: float = 3.0, x_d: float = 0.25,
             damping: float = 2.0) -> Machines:
    """A machine at every generator bus: larger inertia and lower reactance for the units that produce power."""
    bus = np.flatnonzero(case.bus_type != PQ)
    s_gen = pf["s"][bus] + (case.pd[bus] + 1j * case.qd[bus])
    producing = s_gen.real > 0.05
    h = np.where(producing, h_large, h_small)
    x = np.where(producing, x_d * 0.6, x_d)
    v = pf["v"][bus]
    current = np.conj(s_gen / v)
    emf = v + 1j * x * current
    return Machines(bus=bus, h=h, d=np.full(len(bus), damping), x=x, e=np.abs(emf), delta0=np.angle(emf),
                    pm=(emf * np.conj(current)).real)


class Network:
    """The algebraic part: (Y + loads + machine reactances) V = I(E) - I_p(V), for one topology."""

    def __init__(self, case: Case, pf: dict, gen: Machines, p_share: float = 0.0, fault_bus: int | None = None,
                 out: tuple[int, ...] = ()):
        self.gen, self.n = gen, case.n
        y = case.matrices(out)[0].astype(complex)
        vm2 = np.abs(pf["v"]) ** 2
        s_load = case.pd + 1j * case.qd
        y_load = (1 - p_share) * np.conj(s_load) / vm2
        shunt = y_load.copy()
        np.add.at(shunt, gen.bus, 1.0 / (1j * gen.x))
        if fault_bus is not None:
            shunt[fault_bus] += FAULT
        self.y = (y + sparse.diags(shunt)).tocsc()
        self.lu = splu(self.y)
        self.s_p = p_share * s_load                      # constant-power part
        self.v_pf = pf["v"]
        self.y_gen = 1.0 / (1j * gen.x)

    def source(self, delta: np.ndarray) -> np.ndarray:
        i = np.zeros(self.n, complex)
        np.add.at(i, self.gen.bus, self.y_gen * self.gen.e * np.exp(1j * delta))
        return i

    def constant_power_current(self, v: np.ndarray) -> np.ndarray:
        """Current drawn by the constant-power share; turns into an impedance below 0.7 per unit, so that a fault
        does not ask for unbounded current."""
        vm = np.abs(v)
        scale = np.where(vm < 0.7, (vm / 0.7) ** 2, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            i = np.where(vm > 1e-6, np.conj(self.s_p * scale / np.where(vm > 1e-6, v, 1.0)), 0.0)
        return i

    def solve(self, delta: np.ndarray, injection: np.ndarray | None = None, v0: np.ndarray | None = None,
              tol: float = 1e-10) -> np.ndarray:
        """Bus voltages for the given rotor angles (and an extra complex current injection)."""
        src = self.source(delta)
        if injection is not None:
            src = src + injection
        v = self.lu.solve(src)
        if not np.any(self.s_p):
            return v
        v = v if v0 is None else v0
        for _ in range(100):
            new = self.lu.solve(src - self.constant_power_current(v))
            if np.abs(new - v).max() < tol:
                return new
            v = new
        raise RuntimeError("network equations did not converge")

    def reduced(self) -> np.ndarray:
        """Admittance matrix between the internal machine voltages (constant-impedance loads only)."""
        if np.any(self.s_p):
            raise ValueError("a reduced network needs constant-impedance loads")
        m = self.gen.n
        b = np.zeros((self.n, m), complex)
        b[self.gen.bus, np.arange(m)] = self.y_gen
        return np.diag(self.y_gen) - b.T @ self.lu.solve(b)

    def electrical_power(self, delta: np.ndarray, v: np.ndarray) -> np.ndarray:
        emf = self.gen.e * np.exp(1j * delta)
        current = self.y_gen * (emf - v[self.gen.bus])
        return (emf * np.conj(current)).real


def derivative(x: np.ndarray, pe: np.ndarray, gen: Machines, pm: np.ndarray | None = None) -> np.ndarray:
    m = gen.n
    speed = x[m:] - 1.0
    pm = gen.pm if pm is None else pm
    return np.r_[W_S * speed, (pm - pe - gen.d * speed) / (2 * gen.h)]


def rk4(f, x: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def reduced_power(delta: np.ndarray, e: np.ndarray, yred: np.ndarray) -> np.ndarray:
    v = e * np.exp(1j * delta)
    return (v * np.conj(yred @ v)).real


def trapezoidal_ode(f, jac, x: np.ndarray, dt: float, tol: float = 1e-10) -> np.ndarray:
    """One step of x1 = x + dt/2 (f(x) + f(x1)) by Newton's method."""
    f0 = f(x)
    y = x + dt * f0
    eye = np.eye(len(x))
    for _ in range(30):
        r = y - x - 0.5 * dt * (f0 + f(y))
        step = np.linalg.solve(eye - 0.5 * dt * jac(y), r)
        y = y - step
        if np.abs(step).max() < tol:
            return y
    raise RuntimeError("trapezoidal step did not converge")


def reduced_jacobian(x: np.ndarray, gen: Machines, yred: np.ndarray) -> np.ndarray:
    m = gen.n
    delta = x[:m]
    v = gen.e * np.exp(1j * delta)
    i = yred @ v
    # dPe_i / d delta_k = Re( j v_i conj(i_i) [i = k] - v_i conj(j Y_ik v_k) )
    dp = (np.diag(1j * v * np.conj(i)) + v[:, None] * np.conj(yred * v[None, :]) * (-1j)).real
    j = np.zeros((2 * m, 2 * m))
    j[:m, m:] = W_S * np.eye(m)
    j[m:, :m] = -dp / (2 * gen.h)[:, None]
    j[m:, m:] = -np.diag(gen.d / (2 * gen.h))
    return j


def unstable(delta: np.ndarray, h: np.ndarray) -> bool:
    """A machine more than 180 degrees from the centre of inertia has lost synchronism."""
    coi = np.sum(h * delta) / h.sum()
    return bool(np.abs(delta - coi).max() > np.pi)


def simulate(case: Case, pf: dict, gen: Machines, fault_bus: int, trip: int | None, clear: float,
             t_end: float = 5.0, dt: float = 0.01, method: str = "rk4", p_share: float = 0.0,
             stop_when_unstable: bool = True) -> dict:
    """Fault at fault_bus from t = 0 until `clear`, then the branch `trip` is out. Returns time, angles and speeds."""
    during = Network(case, pf, gen, p_share, fault_bus=fault_bus)
    after = Network(case, pf, gen, p_share, out=() if trip is None else (trip,))
    dae = p_share > 0
    reduced = None if dae else (during.reduced(), after.reduced())
    steps = int(round(t_end / dt))
    t = np.arange(steps + 1) * dt
    x = np.r_[gen.delta0, np.ones(gen.n)]
    out = np.empty((steps + 1, 2 * gen.n))
    out[0] = x
    v = pf["v"].copy()
    lost = False
    for k in range(steps):
        stage = 0 if t[k] < clear - 1e-12 else 1
        net = during if stage == 0 else after
        if not dae:
            y = reduced[stage]
            f = lambda s: derivative(s, reduced_power(s[:gen.n], gen.e, y), gen)          # noqa: E731
            if method == "rk4":
                x = rk4(f, x, dt)
            else:
                x = trapezoidal_ode(f, lambda s: reduced_jacobian(s, gen, y), x, dt)
        else:
            def f(s, guess=v):
                volt = net.solve(s[:gen.n], v0=guess)
                return derivative(s, net.electrical_power(s[:gen.n], volt), gen)
            if method == "rk4":
                x = rk4(f, x, dt)
                v = net.solve(x[:gen.n], v0=v)
            else:
                v = net.solve(x[:gen.n], v0=v)
                x, v = trapezoidal_dae(net, gen, x, v, dt)
        out[k + 1] = x
        if unstable(x[:gen.n], gen.h):
            lost = True
            if stop_when_unstable:
                return {"t": t[:k + 2], "delta": out[:k + 2, :gen.n], "speed": out[:k + 2, gen.n:], "stable": False}
    return {"t": t, "delta": out[:, :gen.n], "speed": out[:, gen.n:], "stable": not lost}


def trapezoidal_dae(net: Network, gen: Machines, x: np.ndarray, v: np.ndarray, dt: float,
                    tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """One trapezoidal step of the differential-algebraic system: Newton on (states, voltages) together, with the
    Jacobian of the first iteration reused (quasi-Newton)."""
    m, n = gen.n, net.n
    f0 = derivative(x, net.electrical_power(x[:m], v), gen)

    def residual(z):
        s, volt = z[:2 * m], z[2 * m:2 * m + n] + 1j * z[2 * m + n:]
        r_x = s - x - 0.5 * dt * (f0 + derivative(s, net.electrical_power(s[:m], volt), gen))
        r_v = net.y @ volt - net.source(s[:m]) + net.constant_power_current(volt)
        return np.r_[r_x, r_v.real, r_v.imag]

    z = np.r_[x + dt * f0, v.real, v.imag]
    lu = None
    for it in range(40):
        r = residual(z)
        if np.abs(r).max() < tol:
            return z[:2 * m], z[2 * m:2 * m + n] + 1j * z[2 * m + n:]
        if lu is None or it % 10 == 9:
            lu = splu(dae_jacobian(net, gen, z, dt))
        z = z - lu.solve(r)
    raise RuntimeError("DAE step did not converge")


def dae_jacobian(net: Network, gen: Machines, z: np.ndarray, dt: float) -> sparse.csc_matrix:
    m, n = gen.n, net.n
    delta = z[:m]
    v = z[2 * m:2 * m + n] + 1j * z[2 * m + n:]
    emf = gen.e * np.exp(1j * delta)
    yg = net.y_gen
    # Pe = Re(E conj(yg (E - V_g)))
    cur = yg * (emf - v[gen.bus])
    dp_dd = (1j * emf * np.conj(cur) + emf * np.conj(yg * 1j * emf)).real
    dp_dvr = (-emf * np.conj(yg)).real
    dp_dvi = (-emf * np.conj(yg * 1j)).real
    rows = np.arange(m)
    j11 = sparse.bmat([[sparse.identity(m), -0.5 * dt * W_S * sparse.identity(m)],
                       [sparse.diags(0.5 * dt * dp_dd / (2 * gen.h)),
                        sparse.diags(1 + 0.5 * dt * gen.d / (2 * gen.h))]])
    def coupling(values):
        return sparse.csr_matrix((0.5 * dt * values / (2 * gen.h), (rows, gen.bus)), shape=(m, n))
    j12 = sparse.bmat([[sparse.csr_matrix((m, n)), sparse.csr_matrix((m, n))],
                       [coupling(dp_dvr), coupling(dp_dvi)]])
    dsrc = -yg * 1j * emf                                      # d(-source)/d delta
    a_r = sparse.csr_matrix((dsrc.real, (gen.bus, rows)), shape=(n, m))
    a_i = sparse.csr_matrix((dsrc.imag, (gen.bus, rows)), shape=(n, m))
    j21 = sparse.bmat([[a_r, sparse.csr_matrix((n, m))], [a_i, sparse.csr_matrix((n, m))]])
    # constant-power current, differentiated numerically bus by bus (it is local)
    eps = 1e-7
    base = net.constant_power_current(v)
    d_r = (net.constant_power_current(v + eps) - base) / eps
    d_i = (net.constant_power_current(v + 1j * eps) - base) / eps
    y = net.y
    j22 = sparse.bmat([[y.real + sparse.diags(d_r.real), -y.imag + sparse.diags(d_i.real)],
                       [y.imag + sparse.diags(d_r.imag), y.real + sparse.diags(d_i.imag)]])
    return sparse.bmat([[j11, j12], [j21, j22]], format="csc")


def critical_clearing_time(case: Case, pf: dict, gen: Machines, fault_bus: int, trip: int | None,
                           upper: float = 1.0, tol: float = 0.002, **kwargs) -> float:
    """Longest clearing time that keeps synchronism, by bisection (upper if even that is stable)."""
    if simulate(case, pf, gen, fault_bus, trip, upper, **kwargs)["stable"]:
        return upper
    low, high = 0.0, upper
    while high - low > tol:
        mid = 0.5 * (low + high)
        if simulate(case, pf, gen, fault_bus, trip, mid, **kwargs)["stable"]:
            low = mid
        else:
            high = mid
    return low


def contingencies(case: Case) -> list[tuple[int, int]]:
    """(fault bus, tripped branch) for both ends of every branch whose loss leaves the network connected."""
    from scipy.sparse.csgraph import connected_components

    out = []
    for k in range(case.m):
        keep = np.arange(case.m) != k
        a = sparse.csr_matrix((np.ones(keep.sum()), (case.f[keep], case.t[keep])), shape=(case.n, case.n))
        if connected_components(a, directed=False)[0] == 1:
            out += [(int(case.f[k]), k), (int(case.t[k]), k)]
    return out
