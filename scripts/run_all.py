"""All experiments; writes results/*.csv, results/summary.json and figures/.

    python scripts/run_all.py [part ...]        parts: estimation baddata pmu stability dynamics control learned
The C++/MPI screening is run by scripts/run_screening.sh (Linux or WSL).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gridse import case, control, dynamics, learned, linear, powerflow, stability, wls
from gridse import measurements as ms

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
CASES = ("case14", "case118")


def save(name: str, rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"{name}.csv", index=False, float_format="%.6g")
    print(f"== {name}\n{df.to_string(index=False)}\n", flush=True)
    return df


def estimation() -> None:
    rows = []
    for name in CASES:
        c = case.load(name)
        pf = powerflow.solve(c)
        for plan in ("thin", "full", "double"):
            kind, index = ms.full_plan(c, plan, seed=1)
            model = ms.Model(c, kind, index)
            rng = np.random.default_rng(0)
            errs, js, alarms, seconds = [], [], 0, []
            runs = 300
            for _ in range(runs):
                z = ms.simulate(model, pf["va"], pf["vm"], rng)
                t = time.perf_counter()
                r = wls.estimate(model, z)
                seconds.append(time.perf_counter() - t)
                errs.append(np.mean(np.abs(r["vm"] * np.exp(1j * r["va"]) - pf["v"]) ** 2))
                js.append(r["J"])
                alarms += wls.detect(r, 0.01)
            predicted = np.trace(wls.covariance(r, z))
            rows.append({"case": name, "plan": plan, "measurements": len(kind), "states": 2 * c.n - 1,
                         "voltage_rmse": np.sqrt(np.mean(errs)), "mean_J": np.mean(js), "degrees_of_freedom": r["dof"],
                         "chi2_false_alarm_rate_at_1pct": alarms / runs, "trace_state_covariance": predicted,
                         "median_ms": 1000 * np.median(seconds)})
    save("estimation", rows)


def baddata() -> None:
    rows = []
    for name in CASES:
        c = case.load(name)
        pf = powerflow.solve(c)
        kind, index = ms.full_plan(c, "thin", seed=1)
        model = ms.Model(c, kind, index)
        z0 = ms.simulate(model, pf["va"], pf["vm"], np.random.default_rng(0))
        base = wls.estimate(model, z0)
        rn = wls.normalised_residuals(base, z0)
        critical = int((rn == 0).sum())
        for size in (5, 10, 20, 50):
            rng = np.random.default_rng(size)
            runs = 200 if name == "case14" else 100
            out = {k: [] for k in ("WLS", "WLS, residual removal", "least absolute value")}
            detected = identified = failed = 0
            for _ in range(runs):
                z = ms.simulate(model, pf["va"], pf["vm"], rng)
                k = int(rng.integers(len(z)))
                value = z.value.copy()
                value[k] += size * z.sigma[k] * rng.choice([-1, 1])
                bad = ms.Measurements(z.kind, z.index, value, z.sigma)
                try:
                    plain = wls.estimate(model, bad)
                    cleaned = wls.identify(model, bad)
                    robust = wls.lav(model, bad)
                except RuntimeError:
                    failed += 1
                    continue
                detected += wls.detect(plain, 0.01)
                identified += cleaned["removed"] == [k]
                for label, r in zip(out, (plain, cleaned, robust)):
                    out[label].append(np.mean(np.abs(r["vm"] * np.exp(1j * r["va"]) - pf["v"]) ** 2))
            solved = runs - failed
            rows.append({"case": name, "gross_error_in_sigma": size, "runs": runs, "not_converged": failed,
                         "chi2_detection_rate": detected / solved, "exactly_identified_rate": identified / solved,
                         **{f"rmse {k}": np.sqrt(np.mean(v)) for k, v in out.items()},
                         "measurements": len(kind), "critical_measurements": critical})
    save("baddata", rows)


def pmu() -> None:
    rows = []
    for name in CASES:
        c = case.load(name)
        pf = powerflow.solve(c)
        kind, index = ms.full_plan(c, "full")
        model = ms.Model(c, kind, index)
        for cover in (1, 2):
            buses = linear.place(c, cover)
            est = linear.LinearEstimator(c, buses)
            rng = np.random.default_rng(1)
            errs, seconds = [], []
            for _ in range(500):
                z = est.measure(pf["v"], rng)
                t = time.perf_counter()
                v = est.estimate(z)
                seconds.append(time.perf_counter() - t)
                errs.append(np.mean(np.abs(v - pf["v"]) ** 2))
            lost = 0
            for b in buses:
                try:
                    linear.LinearEstimator(c, buses[buses != b])
                except RuntimeError:
                    lost += 1
            rows.append({"case": name, "estimator": f"linear, PMUs cover {cover}", "pmus": len(buses),
                         "voltage_rmse": np.sqrt(np.mean(errs)), "median_ms": 1000 * np.median(seconds),
                         "single_pmu_losses_that_break_observability": lost})
        errs, seconds = [], []
        for _ in range(100):
            z = ms.simulate(model, pf["va"], pf["vm"], rng)
            t = time.perf_counter()
            r = wls.estimate(model, z)
            seconds.append(time.perf_counter() - t)
            errs.append(np.mean(np.abs(r["vm"] * np.exp(1j * r["va"]) - pf["v"]) ** 2))
        rows.append({"case": name, "estimator": "SCADA WLS, full plan", "pmus": 0,
                     "voltage_rmse": np.sqrt(np.mean(errs)), "median_ms": 1000 * np.median(seconds),
                     "single_pmu_losses_that_break_observability": 0})
    save("pmu", rows)


def collapse_factor(c) -> float:
    """Largest common load factor with a power flow solution (to 0.01)."""
    low, high = 1.0, 8.0
    while high - low > 0.01:
        mid = 0.5 * (low + high)
        try:
            powerflow.solve(c.scaled(mid))
            low = mid
        except RuntimeError:
            high = mid
    return low


def stability_study() -> None:
    rows = []
    for name in CASES:
        c = case.load(name)
        top = collapse_factor(c)
        index = stability.LIndex(c)
        kind, idx = ms.full_plan(c, "thin", seed=1)
        model = ms.Model(c, kind, idx)
        buses = linear.place(c, 1)
        est = linear.LinearEstimator(c, buses)
        for share in (0.0, 0.5, 0.75, 0.9, 0.97):
            factor = 1 + share * (top - 1)
            varied = c.scaled(factor)
            pf = powerflow.solve(varied)
            truth = float(index.worst(pf["v"]))
            rng = np.random.default_rng(int(1000 * share))
            scada, phasor = [], []
            for _ in range(300):
                z = ms.simulate(model, pf["va"], pf["vm"], rng)
                try:
                    r = wls.estimate(model, z)
                    scada.append(float(index.worst(r["vm"] * np.exp(1j * r["va"]))))
                except RuntimeError:
                    pass
                phasor.append(float(index.worst(est.estimate(est.measure(pf["v"], rng)))))
            z = ms.simulate(model, pf["va"], pf["vm"], rng)
            r = wls.estimate(model, z)
            samples = stability.sample_polar(model, r, wls.covariance(r, z), 2000, rng)
            rows.append({"case": name, "load_factor": factor, "collapse_factor": top, "L_true": truth,
                         "L_scada_mean": np.mean(scada), "L_scada_std": np.std(scada),
                         "L_scada_std_from_covariance": float(np.std(index.worst(samples))),
                         "L_pmu_mean": np.mean(phasor), "L_pmu_std": np.std(phasor),
                         "estimator_failures": 300 - len(scada),
                         "scada_p_wrong_side_of_threshold_5pct_below": float(np.mean(np.array(scada) < 0.95 * truth)),
                         "pmu_p_wrong_side_of_threshold_5pct_below": float(np.mean(np.array(phasor) < 0.95 * truth))})
    save("stability", rows)


def dynamics_study() -> None:
    rows = []
    for name in CASES:
        c = case.load(name)
        pf = powerflow.solve(c)
        gen = dynamics.machines(c, pf)
        bus, trip = dynamics.contingencies(c)[0]
        clear = 0.5 * dynamics.critical_clearing_time(c, pf, gen, bus, trip)
        clear = round(clear / 0.02) * 0.02                           # on every grid below
        for share in (0.0, 0.3):
            reference = dynamics.simulate(c, pf, gen, bus, trip, clear, t_end=2.0, dt=0.001, p_share=share,
                                          stop_when_unstable=False)["delta"]
            for method in ("rk4", "trapezoidal"):
                for dt in (0.005, 0.01, 0.02):
                    t = time.perf_counter()
                    run = dynamics.simulate(c, pf, gen, bus, trip, clear, t_end=2.0, dt=dt, method=method,
                                            p_share=share, stop_when_unstable=False)
                    seconds = time.perf_counter() - t
                    step = int(round(dt / 0.001))
                    error = np.abs(run["delta"] - reference[::step]).max()
                    rows.append({"case": name, "model": "ODE" if share == 0 else "DAE, 30% constant power",
                                 "method": method, "dt_s": dt, "max_angle_error_rad": error, "seconds": seconds})
    save("integrators", rows)


def control_study() -> None:
    rows = []
    for name in CASES:
        c = case.load(name)
        pf = powerflow.solve(c)
        gen = dynamics.machines(c, pf)
        pairs = dynamics.contingencies(c)
        chosen = [pairs[i] for i in np.linspace(0, len(pairs) - 1, 8).astype(int)]
        for number, (bus, trip) in enumerate(chosen):
            cct = dynamics.critical_clearing_time(c, pf, gen, bus, trip)
            if cct < 0.02:
                continue
            try:
                system = control.PostFault(c, pf, gen, trip)
            except RuntimeError:
                continue
            for seed in range(3):
                for mode in ("none", "true", "ekf", "raw"):
                    r = control.closed_loop(c, pf, gen, bus, trip, 0.8 * cct, mode, seed=seed, system=system)
                    rows.append({"case": name, "contingency": number, "fault_bus": bus, "tripped_branch": trip,
                                 "seed": seed, "controller": mode, "spread_energy": r["spread_energy"],
                                 "unstable": r["unstable"], "angle_rmse_rad": r["angle_rmse"],
                                 "speed_rmse": r["speed_rmse"],
                                 "speed_rmse_unmeasured": r["speed_rmse_unmeasured"],
                                 "speed_rmse_unmeasured_nominal": r["speed_rmse_unmeasured_if_assumed_nominal"],
                                 "battery_bus": r["bus"]})
            print(name, number, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "control_runs.csv", index=False, float_format="%.6g")
    wide = df.pivot_table(index=["case", "contingency", "seed"], columns="controller", values="spread_energy")
    ratio = wide.div(wide["none"], axis=0).groupby("case").median()
    summary = df.groupby(["case", "controller"]).agg(unstable=("unstable", "mean"),
                                                     speed_rmse_unmeasured=("speed_rmse_unmeasured", "mean"),
                                                     nominal=("speed_rmse_unmeasured_nominal", "mean"))
    summary["median_spread_energy_relative_to_none"] = ratio.stack()
    save("control", summary.reset_index())


def learned_study() -> None:
    rows = []
    for name in CASES:
        rows += learned.compare(case.load(name), n_train=3000, n_test=100)
    save("learned", rows)


def figures() -> None:
    bad = pd.read_csv(RES / "baddata.csv")
    stab = pd.read_csv(RES / "stability.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    d = bad[bad.case == "case118"]
    for col, label in (("rmse WLS", "WLS"), ("rmse WLS, residual removal", "WLS with residual removal"),
                       ("rmse least absolute value", "least absolute value")):
        ax[0].plot(d["gross_error_in_sigma"], d[col], marker="o", label=label)
    ax[0].set(xlabel="size of one gross error (standard deviations)", ylabel="voltage RMSE (p.u.)",
              title="IEEE 118: one bad measurement", yscale="log")
    ax[0].legend(frameon=False, fontsize=8)
    d = stab[stab.case == "case14"]
    ax[1].errorbar(d["load_factor"], d["L_scada_mean"], 2 * d["L_scada_std"], label="SCADA estimate (2 sd)",
                   capsize=3)
    ax[1].errorbar(d["load_factor"] + 0.02, d["L_pmu_mean"], 2 * d["L_pmu_std"], label="PMU estimate (2 sd)",
                   capsize=3)
    ax[1].plot(d["load_factor"], d["L_true"], "k.--", label="true")
    ax[1].set(xlabel="load factor", ylabel="largest L-index", title="IEEE 14: voltage stability indicator")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "baddata_and_stability.png", dpi=150)


def damping_figure() -> None:
    """First chosen contingency of the 14-bus case, seed 0: speed spread and battery injection."""
    c = case.load("case14")
    pf = powerflow.solve(c)
    gen = dynamics.machines(c, pf)
    bus, trip = dynamics.contingencies(c)[0]
    cct = dynamics.critical_clearing_time(c, pf, gen, bus, trip)
    system = control.PostFault(c, pf, gen, trip)
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for mode, label, colour in (("none", "no control", "tab:grey"), ("ekf", "MPC on Kalman estimate", "tab:blue"),
                                ("raw", "MPC on raw measurements", "tab:orange")):
        r = control.closed_loop(c, pf, gen, bus, trip, 0.8 * cct, mode, seed=0, system=system)
        speed = r["states"][:, gen.n:]
        coi = speed @ gen.h / gen.h.sum()
        spread = np.sqrt(((speed - coi[:, None]) ** 2 @ gen.h) / gen.h.sum()) * 50
        ax[0].plot(r["t"], spread, label=label, lw=1, color=colour)
        if mode != "none":
            ax[1].plot(r["t"], r["u"], label=label, lw=1, color=colour)
    ax[0].set(ylabel="speed spread (Hz)")
    ax[1].set(ylabel="battery injection (p.u.)", xlabel="time after clearing (s)")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "damping_case14.png", dpi=150)


PARTS = {"damping": damping_figure, "estimation": estimation, "baddata": baddata, "pmu": pmu, "stability": stability_study,
         "dynamics": dynamics_study, "control": control_study, "learned": learned_study, "figures": figures}

if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    for part in sys.argv[1:] or PARTS:
        start = time.time()
        PARTS[part]()
        print(part, round(time.time() - start), "s", flush=True)
