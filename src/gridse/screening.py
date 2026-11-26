"""Contingency screening in Python (reference, optionally with worker processes) and the input of the C++ kernel."""

from __future__ import annotations

import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import dynamics as dy
from . import powerflow
from .case import Case

DT, T_END, UPPER, TOL = 0.01, 5.0, 1.0, 0.002


def reduced_pair(case: Case, pf: dict, gen: dy.Machines, fault_bus: int, trip: int) -> np.ndarray:
    during = dy.Network(case, pf, gen, fault_bus=fault_bus).reduced()
    after = dy.Network(case, pf, gen, out=(trip,)).reduced()
    return np.stack([during, after])


def write_input(path: Path, case: Case, pf: dict, gen: dy.Machines, pairs: list[tuple[int, int]]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", gen.n, len(pairs)))
        f.write(struct.pack("<dddd", DT, T_END, UPPER, TOL))
        for v in (gen.h, gen.d, gen.e, gen.delta0, gen.pm):
            f.write(np.asarray(v, "<f8").tobytes())
        for bus, trip in pairs:
            f.write(np.ascontiguousarray(reduced_pair(case, pf, gen, bus, trip), "<c16").tobytes())


def _one(args) -> float:
    case, pf, gen, bus, trip = args
    return dy.critical_clearing_time(case, pf, gen, bus, trip, upper=UPPER, tol=TOL, t_end=T_END, dt=DT)


def python_screen(case: Case, pairs: list[tuple[int, int]], workers: int = 1) -> tuple[np.ndarray, float]:
    pf = powerflow.solve(case)
    gen = dy.machines(case, pf)
    jobs = [(case, pf, gen, b, k) for b, k in pairs]
    start = time.perf_counter()
    if workers == 1:
        out = [_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            out = list(pool.map(_one, jobs, chunksize=4))
    return np.array(out), time.perf_counter() - start
