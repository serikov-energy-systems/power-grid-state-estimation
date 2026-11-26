"""Dynamic state estimation (extended Kalman filter) and model predictive damping control after a fault.

Measurements at 50 frames per second: the electrical power of every machine (from the phasors at its terminals)
and the rotor speed of some machines. The filter runs the swing model of the post-fault network with process noise
for unknown mechanical power changes.

Control: a battery injects active power at one bus. The controller linearises the post-fault model at its
equilibrium and, every control step, chooses the injection over a two-second horizon that minimises the
inertia-weighted spread of the machine speeds, subject to the battery rating. The box-constrained quadratic
programme is solved by accelerated projected gradient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from . import dynamics as dy
from .case import Case

SIGMA_P = 0.01            # per unit, electrical power measurement
SIGMA_W = 2e-4            # per unit, speed measurement (10 mHz)


class PostFault:
    """The post-fault system with the battery: reduced matrix and the effect of an injection on the machines."""

    def __init__(self, case: Case, pf: dict, gen: dy.Machines, trip: int | None, bus: int | None = None):
        self.gen = gen
        self.net = dy.Network(case, pf, gen, out=() if trip is None else (trip,))
        self.y = self.net.reduced()
        self.delta_eq = self.equilibrium()
        self.bus = self.best_bus() if bus is None else bus
        self.gamma = self.sensitivity(self.bus)

    def power(self, delta: np.ndarray) -> np.ndarray:
        return dy.reduced_power(delta, self.gen.e, self.y)

    def equilibrium(self) -> np.ndarray:
        """Angles at which all machines accelerate equally (the common frequency drift is not controlled)."""
        gen = self.gen
        m = gen.n
        delta = gen.delta0.copy()
        share = gen.h / gen.h.sum()
        accel = 0.0
        for _ in range(60):
            jac = dy.reduced_jacobian(np.r_[delta, np.ones(m)], gen, self.y)[m:, :m]
            r = (gen.pm - self.power(delta)) - share * accel
            a = np.zeros((m + 1, m + 1))
            a[:m, :m] = jac * (2 * gen.h)[:, None]
            a[:m, m] = -share
            a[m, 0] = 1.0                                           # fix the angle of the first machine
            step = np.linalg.solve(a, -np.r_[r, delta[0] - gen.delta0[0]])
            delta = delta + step[:m]
            accel += step[m]
            if np.abs(step).max() < 1e-10:
                return delta
        raise RuntimeError("no post-fault equilibrium found")

    def sensitivity(self, bus: int, du: float = 1e-4) -> np.ndarray:
        """Change of each machine's electrical power per unit of active power injected at `bus`."""
        delta = self.delta_eq
        v = self.net.solve(delta)
        injection = np.zeros(self.net.n, complex)
        injection[bus] = du * v[bus] / abs(v[bus]) ** 2
        with_u = self.net.solve(delta, injection=injection)
        return (self.net.electrical_power(delta, with_u) - self.net.electrical_power(delta, v)) / du

    def best_bus(self) -> int:
        """The bus whose injection acts most unequally on the machines (per unit of inertia)."""
        share = self.gen.h / self.gen.h.sum()
        scores = []
        for b in range(self.net.n):
            acc = -self.sensitivity(b) / (2 * self.gen.h)
            scores.append(np.sum(self.gen.h * (acc - share @ acc) ** 2))
        return int(np.argmax(scores))

    def derivative(self, x: np.ndarray, u: float, pm: np.ndarray | None = None) -> np.ndarray:
        m = self.gen.n
        pe = self.power(x[:m]) + self.gamma * u
        return dy.derivative(x, pe, self.gen, pm)

    def linear(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Exact zero-order-hold discretisation of the linearised model at the equilibrium."""
        m = self.gen.n
        a = dy.reduced_jacobian(np.r_[self.delta_eq, np.ones(m)], self.gen, self.y)
        b = np.r_[np.zeros(m), -self.gamma / (2 * self.gen.h)]
        block = np.zeros((2 * m + 1, 2 * m + 1))
        block[:2 * m, :2 * m], block[:2 * m, 2 * m] = a, b
        e = expm(block * dt)
        return e[:2 * m, :2 * m], e[:2 * m, 2 * m]


class EKF:
    def __init__(self, system: PostFault, measured_speeds: np.ndarray, x0: np.ndarray, dt: float,
                 sigma_pm: float = 0.02, p0_angle: float = 0.3, p0_speed: float = 0.005):
        self.sys, self.speeds, self.dt = system, measured_speeds, dt
        m = system.gen.n
        self.x = x0.copy()
        self.p = np.diag(np.r_[np.full(m, p0_angle ** 2), np.full(m, p0_speed ** 2)])
        noise = (sigma_pm / (2 * system.gen.h)) ** 2 * dt
        self.q = np.diag(np.r_[np.full(m, 1e-8), noise])
        self.r = np.diag(np.r_[np.full(m, SIGMA_P ** 2), np.full(len(measured_speeds), SIGMA_W ** 2)])

    def update(self, pe: np.ndarray, speed: np.ndarray, u: float) -> np.ndarray:
        """Correct with the measurements taken now, then predict one frame ahead with the injection u."""
        s, m = self.sys, self.sys.gen.n
        jac = dy.reduced_jacobian(self.x, s.gen, s.y)
        dpe = -jac[m:, :m] * (2 * s.gen.h)[:, None]
        h = np.zeros((m + len(self.speeds), 2 * m))
        h[:m, :m] = dpe
        h[m + np.arange(len(self.speeds)), m + self.speeds] = 1.0
        predicted = np.r_[s.power(self.x[:m]) + s.gamma * u, self.x[m:][self.speeds]]
        innovation = np.r_[pe, speed] - predicted
        k = np.linalg.solve(h @ self.p @ h.T + self.r, h @ self.p).T
        self.x = self.x + k @ innovation
        i_kh = np.eye(2 * m) - k @ h
        self.p = i_kh @ self.p @ i_kh.T + k @ self.r @ k.T
        estimate = self.x.copy()
        f = np.eye(2 * m) + self.dt * dy.reduced_jacobian(self.x, s.gen, s.y)
        self.x = dy.rk4(lambda y: s.derivative(y, u), self.x, self.dt)
        self.p = f @ self.p @ f.T + self.q
        return estimate


@dataclass
class DampingMPC:
    system: PostFault
    dt: float = 0.05
    horizon: int = 40
    limit: float = 0.5            # per unit of the system base (50 MW on 100 MVA)
    weight_u: float = 1e-8
    iterations: int = 150

    def __post_init__(self):
        a, b = self.system.linear(self.dt)
        m, n = self.system.gen.n, self.horizon
        share = self.system.gen.h / self.system.gen.h.sum()
        centre = np.eye(m) - np.outer(np.ones(m), share)
        c = np.hstack([np.zeros((m, m)), np.sqrt(self.system.gen.h)[:, None] * centre])
        free, powers = [], np.eye(2 * m)
        for _ in range(n):
            powers = a @ powers
            free.append(c @ powers)
        self.free = np.vstack(free)                              # outputs from the initial state
        forced = np.zeros((m * n, n))
        column, p = [], b.copy()
        for _ in range(n):
            column.append(c @ p)
            p = a @ p
        for j in range(n):
            for i in range(j, n):
                forced[i * m:(i + 1) * m, j] = column[i - j]
        self.forced = forced
        self.hessian = forced.T @ forced + self.weight_u * np.eye(n)
        self.step = 1.0 / np.linalg.eigvalsh(self.hessian).max()
        self.plan = np.zeros(n)

    def control(self, x: np.ndarray) -> float:
        m = self.system.gen.n
        dev = np.r_[x[:m] - self.system.delta_eq, x[m:] - 1.0]
        share = self.system.gen.h / self.system.gen.h.sum()
        dev[:m] -= share @ dev[:m]                               # only angle differences matter
        g = self.forced.T @ (self.free @ dev)
        u = np.r_[self.plan[1:], 0.0]
        v, t = u.copy(), 1.0
        for _ in range(self.iterations):
            new = np.clip(v - self.step * (self.hessian @ v + g), -self.limit, self.limit)
            t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            v = new + (t - 1) / t_new * (new - u)
            u, t = new, t_new
        self.plan = u
        return float(u[0])


def speed_spread_energy(speed: np.ndarray, h: np.ndarray, dt: float) -> float:
    """Integral of the inertia-weighted squared deviation of the speeds from the centre of inertia."""
    coi = speed @ h / h.sum()
    return float(np.sum((speed - coi[:, None]) ** 2 @ h) * dt)


def closed_loop(case: Case, pf: dict, gen: dy.Machines, fault_bus: int, trip: int, clear: float,
                mode: str = "ekf", t_end: float = 10.0, seed: int = 0, bus: int | None = None,
                sigma_pm: float = 0.02, measured_share: float = 0.5, system: PostFault | None = None) -> dict:
    """Fault, clearing, then control. mode: 'none', 'true' (controller sees the true state), 'ekf', 'raw'
    (controller uses the measured speeds, zero where there is none, and the equilibrium angles)."""
    dt_m, dt_c = 0.02, 0.1
    rng = np.random.default_rng(seed)
    system = system or PostFault(case, pf, gen, trip, bus)
    m = gen.n
    speeds = np.sort(rng.choice(m, max(1, int(round(measured_share * m))), replace=False))
    run = dy.simulate(case, pf, gen, fault_bus, trip, clear, t_end=clear, dt=0.001, stop_when_unstable=False)
    x = np.r_[run["delta"][-1], run["speed"][-1]]
    ekf = EKF(system, speeds, np.r_[system.delta_eq, np.ones(m)], dt_m, sigma_pm)
    mpc = DampingMPC(system, dt=dt_c)
    steps = int(round(t_end / dt_m))
    every = int(round(dt_c / dt_m))
    states, estimates, inputs = np.empty((steps, 2 * m)), np.empty((steps, 2 * m)), np.empty(steps)
    pm = gen.pm.copy()
    u = 0.0
    for k in range(steps):
        pe = system.power(x[:m]) + system.gamma * u + SIGMA_P * rng.standard_normal(m)
        w_meas = x[m:][speeds] + SIGMA_W * rng.standard_normal(len(speeds))
        estimate = ekf.update(pe, w_meas, u)
        if k % every == 0 and mode != "none":
            if mode == "true":
                seen = x
            elif mode == "ekf":
                seen = estimate
            else:
                w = np.ones(m)
                w[speeds] = w_meas
                seen = np.r_[system.delta_eq, w]
            u = mpc.control(seen)
        states[k], estimates[k], inputs[k] = x, estimate, u
        pm = gen.pm + 0.98 * (pm - gen.pm) + sigma_pm * np.sqrt(1 - 0.98 ** 2) * rng.standard_normal(m)
        x = dy.rk4(lambda y: system.derivative(y, u, pm), x, dt_m)
    speed = states[:, m:]
    return {"t": np.arange(steps) * dt_m, "states": states, "estimates": estimates, "u": inputs,
            "spread_energy": speed_spread_energy(speed, gen.h, dt_m), "bus": system.bus,
            "angle_rmse": float(np.sqrt(np.mean(((estimates[:, :m] - estimates[:, :m].mean(1, keepdims=True))
                                                  - (states[:, :m] - states[:, :m].mean(1, keepdims=True))) ** 2))),
            "speed_rmse": float(np.sqrt(np.mean((estimates[:, m:] - speed) ** 2))),
            "speed_rmse_unmeasured": float(np.sqrt(np.mean((np.delete(estimates[:, m:], speeds, 1)
                                                            - np.delete(speed, speeds, 1)) ** 2)))
            if len(speeds) < m else 0.0,
            "speed_rmse_unmeasured_if_assumed_nominal": float(np.sqrt(np.mean((np.delete(speed, speeds, 1) - 1) ** 2)))
            if len(speeds) < m else 0.0,
            "unstable": bool(any(dy.unstable(s[:m], gen.h) for s in states))}
