"""Contingency screening: input for the C++ kernel, Python reference and the scaling table.

    python scripts/screening_study.py prepare [--limit N]   writes data/screen_case118.bin
    bash scripts/run_screening.sh data/screen_case118.bin        (Linux or WSL)
    python scripts/screening_study.py analyse            Python reference, comparison, results/screening.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gridse import case, dynamics, powerflow, screening

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
INPUT = ROOT / "data" / "screen_case118.bin"


def setup():
    c = case.load("case118")
    pf = powerflow.solve(c)
    return c, pf, dynamics.machines(c, pf), dynamics.contingencies(c)


def prepare() -> None:
    c, pf, gen, pairs = setup()
    if "--limit" in sys.argv:                       # a short input for continuous integration
        pairs = pairs[:int(sys.argv[sys.argv.index("--limit") + 1])]
    INPUT.parent.mkdir(exist_ok=True)
    screening.write_input(INPUT, c, pf, gen, pairs)
    print(len(pairs), "contingencies,", gen.n, "machines,", INPUT.stat().st_size / 1e6, "MB")


def analyse() -> None:
    c, pf, gen, pairs = setup()
    runs = [json.loads(line) for line in (RES / "screening" / "timings.jsonl").read_text().splitlines() if line]
    t = pd.DataFrame(runs)
    t["mode"] = np.where((t["ranks"] > 1), "MPI", "OpenMP")
    mpi_first = t.groupby([t.index % 7 >= 4, "ranks", "threads"])["seconds"].median().reset_index()
    mpi_first.columns = ["is_mpi", "ranks", "threads", "seconds"]
    base = float(mpi_first.query("not is_mpi and threads == 1")["seconds"].iloc[0])
    rows = [{"kernel": "C++ MPI" if r.is_mpi else "C++ OpenMP", "processes_or_threads": int(max(r.ranks, r.threads)),
             "seconds": r.seconds, "speedup_against_one_thread": base / r.seconds} for r in mpi_first.itertuples()]
    cpp = pd.read_csv(RES / "screening" / "openmp.csv")["critical_clearing_time_s"].to_numpy()
    subset = list(range(0, len(pairs), 12))
    ref, seconds = screening.python_screen(c, [pairs[i] for i in subset], workers=1)
    _, seconds4 = screening.python_screen(c, [pairs[i] for i in subset], workers=4)
    per = seconds / len(subset)
    rows.append({"kernel": "Python (NumPy), one process, extrapolated", "processes_or_threads": 1,
                 "seconds": per * len(pairs), "speedup_against_one_thread": base / (per * len(pairs))})
    rows.append({"kernel": "Python (NumPy), four processes, extrapolated", "processes_or_threads": 4,
                 "seconds": seconds4 / len(subset) * len(pairs),
                 "speedup_against_one_thread": base / (seconds4 / len(subset) * len(pairs))})
    pd.DataFrame(rows).to_csv(RES / "screening.csv", index=False, float_format="%.4g")
    critical = pd.DataFrame({"fault_bus": [p[0] for p in pairs], "tripped_branch": [p[1] for p in pairs],
                             "critical_clearing_time_s": cpp})
    critical.sort_values("critical_clearing_time_s").to_csv(RES / "critical_clearing_times_case118.csv", index=False,
                                                            float_format="%.4g")
    summary = {"contingencies": len(pairs), "python_subset": len(subset),
               "max_abs_difference_cpp_python_s": float(np.abs(cpp[subset] - ref).max()),
               "cct_below_0.2s": int((cpp < 0.2).sum()), "median_cct_s": float(np.median(cpp)),
               "min_cct_s": float(cpp.min())}
    (RES / "screening_summary.json").write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(summary)


if __name__ == "__main__":
    {"prepare": prepare, "analyse": analyse}[sys.argv[1]]()
