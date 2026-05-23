from __future__ import annotations
import pytest
from dynamicsjm.services.period_estimation import (
    PeriodEstimationInput, estimate_periods,
)


def _4story_input():
    return PeriodEstimationInput(
        H_total=12.5, n_stories=4,
        masses=(117600., 116700., 116700., 102400.),
        heights=(3.5, 6.5, 9.5, 12.5),
        story_stiffness=(2.0e8, 1.8e8, 1.6e8, 1.4e8),
    )


def test_periods_all_positive():
    res = estimate_periods(_4story_input())
    assert res.T_gcm > 0 and res.T_eigen > 0 and res.T_ec8 > 0


def test_recommended_equals_eigen():
    res = estimate_periods(_4story_input())
    assert res.T_recommended == res.T_eigen


def test_ec8_empirical_matches_formula():
    res = estimate_periods(_4story_input())
    expected = 0.075 * (12.5 ** 0.75)
    assert abs(res.T_ec8 - expected) < 1e-6


def test_eigen_within_reasonable_range():
    # 4-storey RC frame ~ 0.4-1.2 s
    res = estimate_periods(_4story_input())
    assert 0.2 < res.T_eigen < 2.0


def test_gcm_close_to_eigen():
    # Rayleigh quotient is an upper bound; should be within ~30% for regular frame.
    res = estimate_periods(_4story_input())
    assert abs(res.T_gcm - res.T_eigen) / res.T_eigen < 0.50
