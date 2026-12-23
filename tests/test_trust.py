import numpy as np
import pytest

from gridse import attacks as A, detectors as D, fastwls, measurements as ms, series as S, wls


@pytest.fixture(scope="module")
def small():
    """Six days on the 14-bus case with an artificial daily load, no download."""
    t = np.arange(S.STEPS)
    load = 10000 * (1 + .15 * np.sin(2 * np.pi * t / S.DAY) + .02 * np.sin(2 * np.pi * t / S.WEEK))
    s = S.build("case14", steps=600, load=load)
    f = fastwls.Fast(s.model, s.sigma, s.model.state(s.va.mean(0), s.vm.mean(0)))
    w = D.observe(s, f, s.z, s.zp, 0, np.zeros((2, 27)))
    def part(a, b):
        return D.Window(w.z[a:b], w.zp[a:b], w.step[a:b], w.x[a:b], w.J[a:b], w.rn[a:b], w.vp[a:b], w.x[a - 2:a] if a else w.x[:2])
    return s, f, part, D.Bank(s, part(0, 400), part(400, 500), network=False)


def test_fast_estimator_equals_the_original(small):
    s, f, *_ = small
    z = ms.Measurements(s.model.kind, s.model.index, s.z[7], s.sigma)
    a, b = wls.estimate(s.model, z), f.estimate(s.z[7])
    np.testing.assert_allclose(a["x"], b["x"], atol=1e-7)
    assert a["J"] == pytest.approx(b["J"], abs=1e-6)
    np.testing.assert_allclose(wls.normalised_residuals(a, z), b["rn"], atol=1e-5)


def test_coordinated_change_is_invisible_for_the_residuals(small):
    s, f, *_ = small
    z = s.z[520:524]
    x = [f.estimate(k)["x"] for k in z]
    new, mask, after = A.coordinated(s, z, x, np.array([9, 10]), 1.0)
    for k, n, a in zip(z, new, after):
        e = f.estimate(n)
        assert abs(e["J"] / f.estimate(k)["J"] - 1) < .01
        np.testing.assert_allclose(e["x"], a, atol=2e-3)
    assert 0 < mask[0].sum() < mask.shape[1]


def test_attacks_change_only_what_they_say(small):
    s = small[0]
    g = np.random.default_rng(0)
    new, m = A.gross(s.z[:50], s.sigma, 20, g)
    assert (m.sum(1) == 1).all() and np.allclose(np.abs(new - s.z[:50])[m], 20 * np.broadcast_to(s.sigma, m.shape)[m])
    new, m = A.frozen(s, 100, 8, .2, g)
    assert m.any(1).all() and (np.ptp(new[:, m[0]], axis=0) == 0).all() and np.array_equal(new[~m], s.z[100:108][~m])
    np.testing.assert_array_equal(A.replay(s, 200, 8)[0], s.z[104:112])


def test_captured_pmus_agree_with_the_false_state(small):
    s, f, *_ = small
    x = f.estimate(s.z[520])["x"]
    after = x.copy(); after[5] += .02
    zp = A.captured(s, s.zp[520:521], x[None], after[None], 1.0, np.random.default_rng(0))
    va, vm = s.model.voltages(after)
    va0, vm0 = s.model.voltages(x)
    change = s.pmu.estimate(zp[0]) - s.pmu.estimate(s.zp[520])
    np.testing.assert_allclose(change, vm * np.exp(1j * va) - vm0 * np.exp(1j * va0), atol=1e-6)


def test_pmu_comparison_finds_what_the_residual_test_misses(small):
    s, f, part, bank = small
    x = [f.estimate(k)["x"] for k in s.z[520:528]]
    new = A.coordinated(s, s.z[520:528], x, np.array([9, 10]), 1.0)[0]
    a = bank.alarms(D.observe(s, f, new, s.zp[520:528], 520, part(518, 520).x))
    assert a["comparison with PMU"].all() and a["combined"].all() and a["J (chi-square)"].mean() < .5


def test_forecast_does_not_learn_a_false_state(small):
    d = D.Persistence()
    d.p, d.mean, d.limit = np.eye(1), np.zeros(1), 1.0
    w = D.Window(None, None, np.arange(4), np.array([[0.1], [5.0], [5.0], [0.2]]), None, None, None, np.zeros((2, 1)))
    q = d.score(w)
    assert (q > 1).tolist() == [False, True, True, False]


def test_smaller_p_value_gives_a_higher_combined_score(small):
    bank = small[3]
    q = np.linspace(0, 2000, 50)
    p = bank.p("J (chi-square)", q)
    assert (np.diff(p) <= 1e-12).all() and (p > 0).all()


def test_missing_values_and_loss_of_observability(small):
    from gridse import degraded as G
    from gridse.wls import Unobservable
    s, f, *_ = small
    here = np.ones(s.z.shape[1], bool)
    np.testing.assert_allclose(f.estimate(s.z[3], present=here)["x"], f.estimate(s.z[3])["x"], atol=1e-8)
    here = G.lost(s, .3, True, np.random.default_rng(1))
    assert here.sum() == 60 - 18
    few = np.zeros_like(here); few[:20] = True
    with pytest.raises(Unobservable):
        f.estimate(s.z[3], present=few)


def test_late_values_are_old_values(small):
    from gridse import degraded as G
    s = small[0]
    z = G.late(s, 50, 4, .3, np.random.default_rng(0)); changed = z != s.z[50]
    assert changed.sum() == 18 and np.array_equal(z[changed], s.z[46][changed])


def test_rule_order():
    from gridse import degraded as G
    assert [G.rule(np.array(f), 1, 1) for f in ([.1, 9, 9, 0], [0, 9, 9, 0], [0, 0, 9, 0], [0, 0, 0, 0])] == ["communication", "topology", "attack", "clean"]


def test_attacker_hides_the_most_loaded_line(small):
    from gridse import operator as O
    s, f, *_ = small
    x = f.estimate(s.z[520])["x"]
    def look(y):
        va, vm = s.model.voltages(y)
        return O.flows(s, vm * np.exp(1j * va))
    p = np.abs(look(x)); k = int(np.argmax(p)); limit = np.full(s.case.m, 1e3)
    assert (O.hide(s, x, limit) == 0).all()
    limit[k] = p[k] / 1.05
    c = O.hide(s, x, limit)
    assert abs(look(x + c)[k]) == pytest.approx(.95 * limit[k], rel=1e-6) and (c != 0).sum() == 1
    miss, need = O.judge(np.array([[2., 0], [0, 0]]), np.array([[0., 0], [0, 2]]), np.ones(2))
    assert miss.tolist() == [True, False] and need.tolist() == [False, True]
