import numpy as np
import pytest

from collapse.push import g_of
from collapse.theory import expected_variety, fresh_needed, long_run, simulate, stuck, variety

REAL = np.array([.4, .3, .2, .1])


@pytest.mark.parametrize('a', [0, 0.01, 0.2, 1])
def test_formula_matches_exact_simulation(a):
    sim = variety(simulate(a, 50, 60, REAL, chains=20000))
    want = expected_variety(a, 50, 60, variety(REAL))
    se = sim.std(1) / 20000 ** .5
    assert np.all(np.abs(sim.mean(1) - want) <= 5 * se + 1e-12)


def test_no_fresh_data_decays_geometrically():
    assert np.allclose(expected_variety(0, 100, 30), (1 - 1 / 100) ** np.arange(31))


def test_average_share_never_moves():
    s = simulate(0.02, 50, 80, REAL, chains=40000)
    assert np.allclose(s[-1].mean(0), REAL, atol=0.01)


def test_winner_is_chosen_in_proportion_to_its_real_share():
    s = simulate(0, 20, 400, REAL, chains=20000)[-1]
    assert (s.max(1) == 1).mean() > 0.999
    assert np.allclose((s == 1).mean(0), REAL, atol=0.015)


def test_long_run_is_a_fixed_point():
    assert expected_variety(0.03, 200, 5000)[-1] == pytest.approx(long_run(0.03, 200))


def test_half_survives_with_one_fresh_sample_every_two_generations():
    for n in (100, 1000, 100000):
        assert long_run(0.5 / n, n) == pytest.approx(0.5, abs=0.01)


def test_planner_inverts_the_long_run():
    for keep in (0.1, 0.5, 0.95):
        assert long_run(fresh_needed(300, keep), 300) == pytest.approx(keep)
    with pytest.raises(ValueError):
        fresh_needed(10, 0.95)


def test_push_speeds_up_collapse():
    u = np.full(8, 1 / 8)
    h = [variety(simulate(0, 100, 60, u, chains=4000, push=g))[-1].mean() for g in (1, 1.03)]
    assert h[1] < h[0] - 0.03


def test_push_estimate_recovers_a_known_value():
    c = [40, 25, 15, 8, 5, 4, 2, 1]
    o = np.array(c) ** 1.04
    d = dict(configs=[c], out=[[(o / o.sum()).tolist()] * 3])
    assert g_of(d) == pytest.approx(1.04, abs=1e-3)


def test_stuck_counts_stretches():
    x = np.array([.5, .96, .97, .5, .99, .5])
    f, r = stuck(np.c_[x, 1 - x])
    assert f == pytest.approx(.5) and r == pytest.approx(1.5)
