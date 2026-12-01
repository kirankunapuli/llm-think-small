"""Interval arithmetic, checked against values that can be computed by hand."""

import pytest
from metrics import exact_mcnemar, paired_bootstrap, rate, wilson


def test_wilson_bounds_are_inside_the_unit_interval():
    lo, hi = wilson(19, 20)
    assert 0.0 <= lo <= 0.95 <= hi <= 1.0
    assert lo < 0.95 < hi


def test_wilson_has_width_when_everything_passes():
    lo, hi = wilson(200, 200)
    assert hi == 1.0
    # The normal approximation collapses to [1, 1] here, which is the reason for Wilson.
    assert 0.97 < lo < 0.99


def test_wilson_is_wide_when_everything_fails():
    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert hi > 0.25


def test_wilson_rejects_an_empty_sample():
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_rate_reports_counts_and_point_estimate():
    result = rate(3, 4)
    assert result["accuracy"] == 0.75
    assert result["n"] == 4 and result["correct"] == 3
    assert result["ci_low"] < 0.75 < result["ci_high"]


def test_paired_bootstrap_of_identical_arms_is_zero_width():
    arm = [True, False, True, True, False]
    result = paired_bootstrap(arm, arm)
    assert result["delta"] == 0.0
    assert (result["ci_low"], result["ci_high"]) == (0.0, 0.0)
    assert result["ties"] == 5


def test_paired_bootstrap_counts_wins_and_direction():
    base = [False] * 10
    tuned = [True] * 10
    result = paired_bootstrap(base, tuned)
    assert result["delta"] == 1.0
    assert result["tuned_wins"] == 10 and result["base_wins"] == 0
    assert result["ci_low"] == 1.0 and result["ci_high"] == 1.0


def test_paired_bootstrap_mixed_effect_straddles_zero():
    base = [True, False, True, False, True, False, True, False]
    tuned = [False, True, True, False, True, True, False, False]
    result = paired_bootstrap(base, tuned, iterations=2000, seed=1)
    assert result["ci_low"] <= 0.0 <= result["ci_high"]
    assert result["tuned_wins"] == 2 and result["base_wins"] == 2


def test_paired_bootstrap_rejects_unaligned_arms():
    with pytest.raises(ValueError, match="not paired"):
        paired_bootstrap([True], [True, False])


def test_mcnemar_is_one_when_the_arms_agree():
    assert exact_mcnemar([True, False], [True, False]) == 1.0


def test_mcnemar_is_small_when_every_discordant_pair_favours_tuned():
    base = [False] * 10
    tuned = [True] * 10
    assert exact_mcnemar(base, tuned) == pytest.approx(2 / 2**10)


def test_mcnemar_is_not_fooled_by_agreement():
    # 90 items both arms get right, 10 both get wrong: no evidence of a difference.
    base = [True] * 90 + [False] * 10
    tuned = [True] * 90 + [False] * 10
    assert exact_mcnemar(base, tuned) == 1.0
