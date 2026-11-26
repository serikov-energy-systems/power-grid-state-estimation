import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pytest

from gridse import case, control, dynamics, linear, measurements as ms, powerflow, screening, stability, wls


@pytest.fixture(scope="module")
def c14():
    c = case.load("case14")
    pf = powerflow.solve(c)
    return c, pf, dynamics.machines(c, pf)


@pytest.mark.parametrize("name", ["case14", "case118"])
def test_power_flow_matches_pandapower(name):
    c = case.load(name)
    pf = powerflow.solve(c, flat=True)
    net = getattr(pn, name)()
    pp.runpp(net, numba=False)
    assert np.abs(pf["vm"] - net.res_bus.vm_pu.to_numpy()).max() < 1e-6
    assert np.abs(pf["va"] - np.deg2rad(net.res_bus.va_degree.to_numpy())).max() < 1e-6


def test_jacobian_matches_finite_differences(c14):
    c, pf, _ = c14
    kind, index = ms.full_plan(c, "double")
    model = ms.Model(c, kind, index)
    x = model.state(pf["va"], pf["vm"])
    h, jac = model.evaluate(x)
    assert np.allclose(h, model.values(x))
    d = np.random.default_rng(0).standard_normal(len(x))
    numeric = (model.values(x + 1e-6 * d) - model.values(x - 1e-6 * d)) / 2e-6
    assert np.abs(numeric - jac @ d).max() < 1e-6


def noisy(c14, plan="thin", seed=0):
    c, pf, _ = c14
    kind, index = ms.full_plan(c, plan, seed=1)
    model = ms.Model(c, kind, index)
    return c, pf, model, ms.simulate(model, pf["va"], pf["vm"], np.random.default_rng(seed))


def test_exact_measurements_give_the_exact_state(c14):
    c, pf, model, z = noisy(c14)
    exact = ms.Measurements(z.kind, z.index, model.values(model.state(pf["va"], pf["vm"])), z.sigma)
    r = wls.estimate(model, exact)
    assert np.abs(r["vm"] - pf["vm"]).max() < 1e-8 and r["J"] < 1e-10 and not wls.detect(r)


def test_gross_error_is_detected_identified_and_removed(c14):
    c, pf, model, z = noisy(c14, "double")     # with a thin plan some errors move to a correlated neighbour
    value = z.value.copy()
    value[20] += 30 * z.sigma[20]
    bad = ms.Measurements(z.kind, z.index, value, z.sigma)
    assert wls.detect(wls.estimate(model, bad))
    cleaned = wls.identify(model, bad)
    assert cleaned["removed"] == [20]
    robust = wls.lav(model, bad)
    error = lambda r: np.abs(r["vm"] - pf["vm"]).max()                               # noqa: E731
    assert error(cleaned) < 0.01 and error(robust) < 0.01


def test_unobservable_plan_is_recognised(c14):
    c, _, _ = c14
    kind, index = ms.full_plan(c)
    keep = kind == ms.VM
    assert not wls.observable(ms.Model(c, kind[keep], index[keep]))


def test_pmu_placement_covers_every_bus_and_survives_one_loss(c14):
    c, pf, _ = c14
    one, two = linear.place(c, 1), linear.place(c, 2)
    assert len(one) == 4 and len(two) > len(one)
    for lost in two:
        linear.LinearEstimator(c, two[two != lost])
    est = linear.LinearEstimator(c, two)
    z = est.h @ np.r_[pf["v"].real, pf["v"].imag]
    assert np.abs(est.estimate(z) - pf["v"]).max() < 1e-8


def test_l_index_rises_with_load(c14):
    c, pf, _ = c14
    index = stability.LIndex(c)
    heavy = powerflow.solve(c.scaled(2.0))
    assert 0 < index.worst(pf["v"]) < index.worst(heavy["v"]) < 1


def test_machines_start_in_equilibrium(c14):
    c, pf, gen = c14
    y = dynamics.Network(c, pf, gen).reduced()
    assert np.abs(dynamics.reduced_power(gen.delta0, gen.e, y) - gen.pm).max() < 1e-10


@pytest.mark.parametrize("share", [0.0, 0.3])
def test_integrators_agree_and_converge(c14, share):
    c, pf, gen = c14
    bus, trip = dynamics.contingencies(c)[0]
    run = lambda method, dt: dynamics.simulate(c, pf, gen, bus, trip, 0.02, t_end=0.4, dt=dt, method=method,  # noqa: E731
                                               p_share=share, stop_when_unstable=False)["delta"][-1]
    reference = run("rk4", 0.001)
    assert np.abs(run("trapezoidal", 0.001) - reference).max() < 1e-3
    coarse, fine = (np.abs(run("trapezoidal", dt) - reference).max() for dt in (0.02, 0.01))
    assert fine < coarse


def test_critical_clearing_time_separates_stable_from_unstable(c14):
    c, pf, gen = c14
    bus, trip = dynamics.contingencies(c)[0]
    cct = dynamics.critical_clearing_time(c, pf, gen, bus, trip, t_end=3.0)
    assert dynamics.simulate(c, pf, gen, bus, trip, cct, t_end=3.0)["stable"]
    assert not dynamics.simulate(c, pf, gen, bus, trip, cct + 0.01, t_end=3.0)["stable"]


def test_screening_input_has_the_stated_size(c14, tmp_path):
    c, pf, gen = c14
    pairs = dynamics.contingencies(c)[:3]
    path = tmp_path / "in.bin"
    screening.write_input(path, c, pf, gen, pairs)
    assert path.stat().st_size == 8 + 32 + 5 * 8 * gen.n + 3 * 2 * 16 * gen.n ** 2


def test_damping_controller_reduces_the_oscillation(c14):
    c, pf, gen = c14
    bus, trip = dynamics.contingencies(c)[0]
    system = control.PostFault(c, pf, gen, trip)
    assert system.gamma.sum() == pytest.approx(-1.0, abs=0.1)
    kwargs = dict(system=system, t_end=4.0, sigma_pm=0.0)
    none = control.closed_loop(c, pf, gen, bus, trip, 0.02, "none", **kwargs)
    ekf = control.closed_loop(c, pf, gen, bus, trip, 0.02, "ekf", **kwargs)
    assert ekf["spread_energy"] < 0.7 * none["spread_energy"]
    assert np.abs(ekf["u"]).max() <= 0.5 + 1e-9
    assert ekf["speed_rmse_unmeasured"] < ekf["speed_rmse_unmeasured_if_assumed_nominal"]
