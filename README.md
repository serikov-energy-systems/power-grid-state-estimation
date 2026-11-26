# Can the control room trust the state of the grid? State estimation, bad data, monitoring and control on IEEE test cases

What is the state of a power system worth when measurements are wrong or missing, how certain is a voltage stability
indicator computed from it, and can a controller act on it fast enough to damp a disturbance? This project builds the
chain on the IEEE 14-bus and 118-bus test cases: AC power flow, weighted least squares state estimation with bad data
detection, linear estimation from synchrophasors with optimal PMU placement, a data-driven estimator for comparison,
a voltage stability indicator with its uncertainty, multi-machine dynamics as ODE and DAE, an extended Kalman filter
with model predictive damping control, and contingency screening in C++ with OpenMP and MPI.

All measurements, noise levels, machine data and the battery are synthetic or assumed; the network data are the IEEE
test cases as shipped with pandapower. A study of methods, not of any real grid.

## Main findings

- **Removing the bad measurement beats ignoring it and beats the robust estimator here.** With one gross error of 20
  standard deviations the chi-square test detects it in 95% (118-bus) to 100% (14-bus) of runs and the largest
  normalised residual identifies it exactly in 97%. At 50 standard deviations the voltage error is 0.0047 p.u. for plain
  least squares, 0.0027 after removal and 0.0031 for the least absolute value estimator (118-bus). Errors of 5 standard
  deviations are mostly invisible (detected in 28% and 2% of runs), and in a thin plan an error can move to a correlated
  neighbour.
- **Synchrophasors make the estimate linear and three orders of magnitude faster.** Four PMUs observe the 14-bus system
  and 32 the 118-bus system, but then every single PMU loss breaks observability; 9 and 68 PMUs survive any one loss and
  roughly halve the voltage error of the minimal sets. One linear estimate takes 0.05 to 0.1 ms against 60 to 90 ms for this implementation of
  iterative least squares.
- **A neural network is a useful second estimator, not a replacement.** On clean data it matches least squares; with 30%
  of measurements missing it still answers, while least squares is unobservable in 13% (14-bus) and 82% (118-bus) of
  cases; with one gross error its error grows to 2 to 8 times that of least squares with residual removal, and at loads
  outside its training range to 2 to 3 times.
- **The uncertainty of the stability indicator can be read from the estimator.** The spread of the largest L-index over
  300 noisy estimates agrees with the spread predicted from the state covariance within 10% at every loading up to 97% of
  the way to collapse.
- **Damping control needs the filter.** A battery controlled by model predictive control on the Kalman estimate lowers
  the integrated speed spread after a fault by a median of 45% (14-bus) and 11% (118-bus, 8 faults and 3 noise draws
  each), within a few percent of control with the true state. The same controller on raw measurements, without a filter,
  makes the oscillation worse in the median and loses synchronism in 2 of 24 runs on the 14-bus system. The filter lowers
  the error of the unmeasured machine speeds to a quarter to a ninth of that of assuming nominal speed.
- **Screening all 354 line faults of the 118-bus system takes 4.4 s** (critical clearing times by bisection) in C++ with
  8 OpenMP threads on a 4-core laptop, against about 100 s in single-process NumPy; the C++ results equal the Python
  results on the checked subset.

![Bad data and stability](figures/baddata_and_stability.png)

## Results

### State estimation ([results/estimation.csv](results/estimation.csv))

Noise: voltage magnitude 0.004, injections 0.01, flows 0.008 p.u. 300 runs per plan.

| Case and plan | Measurements / states | Voltage RMSE, p.u. | Mean J / degrees of freedom | False alarms at 1% |
|---|---|---|---|---|
| 14, thin (75% of injections and flows) | 60 / 27 | 0.0024 | 33.0 / 33 | 1.0% |
| 14, full | 82 / 27 | 0.0019 | 54.8 / 55 | 0.3% |
| 14, both ends of every line | 122 / 27 | 0.0018 | 95.2 / 95 | 1.0% |
| 118, thin | 573 / 235 | 0.0028 | 340 / 338 | 1.3% |
| 118, full | 726 / 235 | 0.0011 | 494 / 491 | 0.3% |
| 118, both ends | 1,098 / 235 | 0.0009 | 866 / 863 | 0.7% |

The threshold for the largest normalised residual is set by the Bonferroni rule (about 3.8 to 4.4 for these sizes): the
textbook value 3 removed four good measurements together with the bad one on the 118-bus case.

### Bad data ([results/baddata.csv](results/baddata.csv)), PMUs ([results/pmu.csv](results/pmu.csv)), learned estimator ([results/learned.csv](results/learned.csv))

| Voltage RMSE, p.u. (118-bus) | Network | Least squares |
|---|---|---|
| Clean | 0.0031 | 0.0032 |
| 30% of measurements missing | 0.0076 | 0.0135 on the 18% of cases it can solve |
| One gross error (30 standard deviations) | 0.0053 | 0.0027 with residual removal |
| Load 1.3 to 1.4 times, training 0.8 to 1.2 | 0.0084 | 0.0028 |

### Dynamics ([results/integrators.csv](results/integrators.csv))

Classical machine model with assumed inertia, damping and reactances; loads as impedances (ODE) or 30% constant power
(DAE, solved either by network iteration inside Runge-Kutta stages or simultaneously with the implicit trapezoidal
rule). Against a 1 ms reference the explicit method converges with fourth order and the trapezoidal rule with second:
at 10 ms the largest angle error is about 3e-6 rad against 2e-3 to 4e-3 rad. The model is not stiff, so the implicit
method buys no stability here and takes 2.5 to 6 times longer.

### Damping control ([results/control.csv](results/control.csv))

Fault cleared at 80% of the critical clearing time; unknown random mechanical power changes; electrical power of every
machine and the speed of half of them measured 50 times a second; one battery of 0.5 p.u. at the bus that acts most
unequally on the machines; two-second horizon every 100 ms.

![Damping](figures/damping_case14.png)

The controller weights the battery power near zero and therefore keeps a standing injection that holds the angle
differences at the post-fault equilibrium; a real device has an energy limit and should be penalised for this.

### Contingency screening ([results/screening.csv](results/screening.csv))

| Kernel | 1 | 2 | 4 | 8 (threads or ranks) |
|---|---|---|---|---|
| C++ OpenMP, seconds | 13.3 | 8.2 | 5.5 | 4.4 |
| C++ MPI (one node), seconds | 13.0 | 8.4 | 5.8 | |

Laptop with 4 physical cores; dynamic scheduling for threads, a fixed round-robin split for ranks; MPI results equal the
OpenMP results byte for byte. The most critical faults ([results/critical_clearing_times_case118.csv](results/critical_clearing_times_case118.csv))
allow 29 ms; 122 of 354 allow less than 0.2 s with these assumed machine data.

## Code

| File | Content |
|---|---|
| `src/gridse/case.py`, `powerflow.py` | Test cases as arrays, admittance matrices, Newton-Raphson (checked against pandapower to 1e-6) |
| `measurements.py`, `wls.py` | Measurement model with analytic Jacobian, estimation, observability, chi-square test, normalised residuals, least absolute value |
| `linear.py`, `stability.py`, `learned.py` | PMU placement (integer programme), linear estimator, L-index with uncertainty, neural estimator |
| `dynamics.py`, `control.py` | ODE and DAE simulation, critical clearing time, extended Kalman filter, model predictive control |
| `screening.py`, `cpp/screen.cpp` | Python reference and the C++ kernel (OpenMP, MPI) |

## Run

```
pip install -e ".[test]"
pytest
python scripts/run_all.py                         # about 25 minutes, results/ and figures/
python scripts/screening_study.py prepare
bash scripts/run_screening.sh data/screen_case118.bin    # Linux or WSL with g++ and OpenMPI
python scripts/screening_study.py analyse
```

## Limitations

Synthetic measurements with independent Gaussian errors and one gross error at a time (no conforming multiple bad
data, no topology or parameter errors); the filter and the controller know the post-fault network; classical machine
model without exciters, governors or converter-based generation; positive-sequence, balanced network; single-node
timings on a laptop, no cluster and no GPU; no hardware in the loop.
