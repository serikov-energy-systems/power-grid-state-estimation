"""The C++ kernel gives the Python results; skipped where no g++ is available."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridse import case, dynamics, powerflow, screening

SOURCE = Path(__file__).resolve().parents[1] / "cpp" / "screen.cpp"


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_cpp_screening_matches_python(tmp_path):
    c = case.load("case14")
    pf = powerflow.solve(c)
    gen = dynamics.machines(c, pf)
    pairs = dynamics.contingencies(c)[:4]
    screening.write_input(tmp_path / "in.bin", c, pf, gen, pairs)
    exe = tmp_path / "screen"
    subprocess.run(["g++", "-O2", "-fopenmp", str(SOURCE), "-o", str(exe)], check=True)
    subprocess.run([str(exe), str(tmp_path / "in.bin"), str(tmp_path / "out.csv")], check=True)
    cpp = pd.read_csv(tmp_path / "out.csv")["critical_clearing_time_s"].to_numpy()
    python, _ = screening.python_screen(c, pairs)
    assert np.allclose(cpp, python, atol=1e-9)
