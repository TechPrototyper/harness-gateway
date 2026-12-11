"""AP-20: the paired statistics of the harness."""

from __future__ import annotations

import math

import pytest

from eval import stats
from gateway.stages.route import stats as route_stats


def test_pair_counts_only_items_present_in_both():
    a = {"1": 1, "2": 1, "3": 0, "4": 0, "only-a": 1}
    b = {"1": 1, "2": 0, "3": 1, "4": 0, "only-b": 1}
    p = stats.pair(a, b)
    assert (p.n, p.both, p.only_first, p.only_second, p.neither) == (4, 1, 1, 1, 1)
    assert p.difference_pp == 0.0


def test_mcnemar_matches_exact_binomial_and_the_router_module():
    p = stats.Pair(n=100, both=60, neither=20, only_first=5, only_second=15)
    assert stats.mcnemar(p) == pytest.approx(route_stats.mcnemar_exact_p(5, 15))
    assert stats.mcnemar(p) == pytest.approx(stats.exact_binomial_p(5, 20, 0.5))
    assert stats.mcnemar(p) == pytest.approx(0.0414, abs=1e-3)  # 2 * P(X <= 5 | n=20, 0.5)


def test_exact_binomial_known_values():
    assert stats.exact_binomial_p(9, 10, 0.5) == pytest.approx(0.02148, abs=1e-4)
    assert stats.exact_binomial_p(9, 10, 0.5, alternative="greater") == pytest.approx(0.01074, abs=1e-4)
    assert stats.exact_binomial_p(1, 10, 0.5, alternative="less") == pytest.approx(0.01074, abs=1e-4)
    assert stats.exact_binomial_p(5, 10, 0.5) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        stats.exact_binomial_p(11, 10)


def test_mcnemar_without_discordant_pairs_is_one():
    assert stats.mcnemar(stats.Pair(10, 5, 5, 0, 0)) == 1.0


def test_non_inferiority_needs_evidence_not_silence():
    # nothing discordant on 100 items proves nothing at a margin of 1 point
    silent = stats.Pair(100, 70, 30, 0, 0)
    assert not stats.non_inferior(silent).non_inferior
    # large sample, tiny difference: clearly within a 1-point margin
    big = stats.Pair(5000, 4000, 900, 50, 50)
    assert stats.non_inferior(big).non_inferior
    # a real loss is not non-inferior
    loss = stats.Pair(500, 300, 100, 60, 40)
    assert not stats.non_inferior(loss, margin_pp=1.0).non_inferior


def test_superior_is_one_sided_and_exact():
    assert stats.superior(stats.Pair(100, 50, 30, 2, 18))
    assert not stats.superior(stats.Pair(100, 50, 30, 18, 2))
    assert not stats.superior(stats.Pair(100, 50, 30, 5, 8))  # 8 of 13, p ~ 0.29


def test_noise_floor_and_beyond_noise():
    run1 = {str(i): 1 if i % 10 else 0 for i in range(200)}
    run2 = dict(run1)
    for i in (3, 14, 25, 36):  # four items flip: the arm is not reproducible
        run2[str(i)] = 1 - run2[str(i)]
    floor = stats.noise_floor(run1, run2)
    assert floor.n == 200 and floor.discordant == 4
    assert floor.instability_pp == pytest.approx(2.0)
    assert floor.upper_pp > abs(floor.difference_pp)
    small = stats.Pair(200, 150, 30, 8, 12)
    assert not stats.beyond_noise(small, floor)  # not even significant
    big = stats.Pair(200, 100, 40, 2, 58)
    assert stats.beyond_noise(big, floor)
    # a significant effect smaller than the floor does not count
    wide = stats.NoiseFloor(200, 40, 0.0, 20.0, 15.0, 1.0)
    assert not stats.beyond_noise(stats.Pair(200, 100, 40, 20, 40), wide)


def test_noise_floor_of_identical_runs_is_zero_instability():
    run = {str(i): i % 2 for i in range(50)}
    floor = stats.noise_floor(run, dict(run))
    assert floor.discordant == 0 and floor.instability_pp == 0.0 and floor.p_two_sided == 1.0


def test_wilson_interval():
    lo, hi = stats.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert stats.wilson(0, 10)[0] == 0.0
    assert math.isnan(stats.wilson(0, 0)[0])
