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

## v0.2: corrupted data, and what tells the operator that something is wrong

The classical bad data test looks for measurements that contradict each other. A false data set that fits the network
equations passes it. Version 0.2 asks which other checks find such data, with eight weeks of 15-minute steps on both
networks (load shape: German load from SMARD, 13 January to 9 March 2025; every bus with its own deviation, assumed 3%,
AR(1) 0.95). Weeks 1 to 4 train, weeks 5 and 6 set every threshold at the 99th percentile of clean scores, weeks 7 and 8
are the test. All attacks are simulated.

**Attacks** (`attacks.py`). A gross error in one value; a coordinated change z' = z + h(x + c) - h(x) that shifts the
angles of a bus and its neighbours, at once or slowly, by an attacker who knows the network and works with an own estimate
of the state; replay of the same hours of the day before; sensors that freeze. Synchrophasors (4 and 32 units, the
smallest observable sets) are out of reach of the attacker, except in the sensitivity run.

**Detectors** (`detectors.py`). J and the largest normalised residual; the distance between the SCADA estimate and the
synchrophasor estimate; two forecasts of the state (last step, ridge) that never learn from a step with an alarm; an
autoencoder on the measurements (three seeds); and a combination by the smallest p-value.

![Share of steps with an alarm](figures/trust_detection.png)

- **Residual tests are blind to coordinated data, as theory says.** A shift of 2 degrees changes J by less than 0.05% on
  both networks, and the alarm rate stays at the false alarm rate of 0 to 2%. Replayed data pass as well.
- **An independent source is the best protection.** The comparison with synchrophasors finds a shift of 0.5 degrees in 97
  to 100% of the steps and replayed data in 84 to 89% (14-bus) and 100% (118-bus). The autoencoder also finds shifts from
  0.5 degrees (91 and 95%) but not replay, because the data of yesterday look normal.
- **Forecasts alone are weak.** They notice a jump, but a shift that grows to 1 degree within four hours is found by the
  ridge forecast in only 60% (14-bus) and 15% (118-bus) of the steps, and frozen sensors almost never.
- **What stays hidden.** A shift of 0.1 degrees is found by the combination in 33% and 62% of the steps, 5% frozen sensors
  for one hour in 5% and 34%.
- **The combination is the most even choice, not the best everywhere.** It is within a few points of the best single
  detector in most rows. Its false alarm rate on the test weeks is 1.6% (95% interval 1.0 to 2.2%) and 0.2% (0.0 to 0.4%)
  instead of the intended 1%.
- **Captured synchrophasors weaken the check only slightly here.** With 30% of the units (1 of 4, 10 of 32, chosen at
  random) reporting the false state, the comparison still finds a shift of 1 degree in 94 to 95% of the steps. An attacker
  who captures exactly the units near the attacked buses was not tested and would do better.

The numbers are shares of steps, because over a window of many steps every detector also alarms by chance: for 12 hours
the chance is 38%. Intervals, time to the first alarm and the share of attacks found at least once are in
`results/trust/detection_*.csv`.

**A wrong line status.** A line is out of service but the model still contains it. All lines that do not split the network
are tested (19 with 20 states each, 177 with 3 states each).

| | 14-bus, flow measured | 14-bus, not measured | 118-bus, flow measured | 118-bus, not measured |
|---|---|---|---|---|
| J raises an alarm | 90% | 96% | 96% | 97% |
| Largest residual points at the line | 56% | 8% | 60% | 9% |
| Line found by re-estimation | 98% | 96% | 98% | 97% |

Re-estimation takes the lines at the five largest residuals, removes one at a time and keeps the model with the smallest J.
In 3 of 531 cases on the 118-bus system the estimate with the wrong model did not converge; they are not in the table.
The method assumes that one line status is wrong and all measurements are honest.

**Lost and late data** (`degraded.py`, `results/trust/missing_*.csv`). Values are lost at random or all around one bus, or
30% of the values are one or four steps old without a time stamp. "Not observable" is the share of cases in which the
remaining values do not fix the state.

| | 14-bus: not observable | Voltage RMSE, least squares / network | 118-bus: not observable | Voltage RMSE, least squares / network |
|---|---|---|---|---|
| Nothing lost | 0% | 0.0025 / 0.0019 | 0% | 0.0027 / 0.0029 |
| 10% lost at random | 0.5% | 0.0030 / 0.0026 | 26% | 0.0033 / 0.0037 |
| 30% lost at random | 16% | 0.0126 / 0.0034 | 82% | 0.0100 / 0.0063 |
| 10% lost in one area | 12% | 0.0118 / 0.0025 | 100% | none / 0.0040 |
| 30% late by four steps | 0% | 0.0054 / 0.0041 | 0% | 0.0055 / 0.0045 |

Both errors refer to the cases that least squares can solve (118-bus, one area: all cases). The neural estimator of v0.1
always answers, but it was trained on the first four of the same eight weeks, a favourable setting. A failed regional link
is much worse than the same number of losses spread over the network.

**What is wrong?** (`results/trust/causes_*.csv`) A rule with three numbers (share of missing values, J, distance to the
synchrophasors) names the cause: clean, communication, network model or attack. It is right in 86% of the cases on both
networks. Logistic regression on the same three numbers, trained on other weeks and other lines, reaches 82% (14-bus) and
87% (118-bus): learning adds nothing here. Two errors are built in: a gross error looks like a wrong line, and late data
without a time stamp are mostly called clean (14-bus, 68%) or a wrong line (118-bus, 57%).

**What does it mean for a decision?** (`operator.py`, `results/trust/operator_*.csv`) An operator acts when a line looks
overloaded. The attacker moves one angle so that the most loaded line seems to be at 95% of its limit. In twelve windows of
six hours the load is higher, half of the windows are attacked. Limits are assumed: 1.05 times the 99.5th percentile of the
flow in the training weeks, at least 0.1 p.u.

| Per 1,000 steps: missed overloads / needless actions | 14-bus, load +20% | 118-bus, load +10% | 118-bus, load +20% |
|---|---|---|---|
| Trust the estimate | 24.0 / 13.7 | 8.4 / 8.6 | 49.7 / 51.5 |
| J, on alarm use the synchrophasors | 24.0 / 13.5 | 8.4 / 9.3 | 49.9 / 51.9 |
| Combination, on alarm use the synchrophasors | 13.4 / 16.1 | 5.4 / 10.8 | 47.8 / 61.6 |
| Always use the synchrophasors | 14.3 / 20.7 | 4.1 / 52.5 | 47.6 / 93.6 |

![Expected cost](figures/trust_cost.png)

- The J test does not help the operator at all, because this attack is built to pass it.
- The combination avoids 44% of the missed overloads on the 14-bus system and 36% on the 118-bus system with 10% more
  load. With 20% more load on the 118-bus system it avoids only 4%, and it pays only if a miss costs more than about five
  needless actions: many lines are then slightly above their limit at once, and no estimate shows all of them.
- Always using the synchrophasors is the simple alternative. It misses about as few overloads but acts without need more
  often, because the smallest observable set of units is noisy.
- Small attacks are enough when the overload is small. The shift needed was 0.8 degrees (14-bus) and 1.8 degrees (118-bus)
  in the mean of the largest values with 20% more load, but only 0.5 degrees with 10% (118-bus).

Two choices were made after the first run and are therefore stated here. The planned load of +10% gave two overloaded steps
on the monitored lines of the 14-bus system, so +20% was added. And on small lines the error of the estimate is as large as
the limit itself, so the table uses only lines whose flow error in the training weeks is below 2% of the limit (10 of 20 and
126 of 186). The results for all lines are in the same files; there the 118-bus operator would act without need in three
of four steps.

**Limits of v0.2.** The noise is Gaussian and its size is known; the detectors were trained on the same kind of data they
are tested on; the attacker does not adapt to the detectors; the network model is exact except for the one line. After an
alarm the forecast detectors go on from their own forecast and can stay in alarm after the attack is over: with 20% more
load the combination raised an alarm in 33% (14-bus) and 23% (118-bus) of all steps. There is no test bed.

## Code

| File | Content |
|---|---|
| `src/gridse/case.py`, `powerflow.py` | Test cases as arrays, admittance matrices, Newton-Raphson (checked against pandapower to 1e-6) |
| `measurements.py`, `wls.py` | Measurement model with analytic Jacobian, estimation, observability, chi-square test, normalised residuals, least absolute value |
| `linear.py`, `stability.py`, `learned.py` | PMU placement (integer programme), linear estimator, L-index with uncertainty, neural estimator |
| `dynamics.py`, `control.py` | ODE and DAE simulation, critical clearing time, extended Kalman filter, model predictive control |
| `series.py`, `fastwls.py`, `attacks.py`, `detectors.py`, `degraded.py`, `operator.py` | v0.2: eight weeks of states and measurements, fast repeated estimation, corrupted, lost and late data, detectors, operator |
| `screening.py`, `cpp/screen.cpp` | Python reference and the C++ kernel (OpenMP, MPI) |

## Run

```
pip install -e ".[test]"
pytest
python scripts/run_all.py                         # about 25 minutes, results/ and figures/
python scripts/screening_study.py prepare
bash scripts/run_screening.sh data/screen_case118.bin    # Linux or WSL with g++ and OpenMPI
python scripts/screening_study.py analyse
pip install -e ".[ml]"                            # v0.2 in parts, case14 or case118
python scripts/run_trust.py detect case14 100     # 118-bus: 60 attacks each, about 15 minutes
python scripts/run_trust.py topology case118 3
python scripts/run_trust.py sensitivity case118 40
python scripts/run_trust.py missing case118 200
python scripts/run_trust.py causes case118 200
python scripts/run_trust.py operator case118 4
python scripts/trust_figure.py && python scripts/trust_cost.py
```

## Limitations

Synthetic measurements with independent Gaussian errors; one gross error at a time in v0.1 (coordinated errors and a wrong
line status only in v0.2, no parameter errors); the filter and the controller know the post-fault network; classical machine
model without exciters, governors or converter-based generation; positive-sequence, balanced network; single-node
timings on a laptop, no cluster and no GPU; no hardware in the loop.

Code: MIT licence. Data keep the licences of their sources.
