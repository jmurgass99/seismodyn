from __future__ import annotations
import pytest
from dynamicsjm.services.ddbd import DDBDInput, design_ddbd


def _4story_frame():
    return DDBDInput(
        n_stories=4,
        masses=(117600.0, 116700.0, 116700.0, 102400.0),
        heights=(3.5, 6.5, 9.5, 12.5),
        target_drift=0.02, mu_target=3.0,
    )


def test_ddbd_returns_positive_Vb():
    res = design_ddbd(_4story_frame())
    assert res.Vb > 0 and res.Te > 0 and res.Ke > 0


def test_ddbd_delta_profile_increasing():
    res = design_ddbd(_4story_frame())
    for i in range(1, 4):
        assert res.delta_profile[i] >= res.delta_profile[i - 1]


def test_ddbd_Me_less_than_total():
    res = design_ddbd(_4story_frame())
    total = sum((117600, 116700, 116700, 102400))
    assert 0 < res.Me < total


def test_ddbd_higher_ductility_higher_damping():
    base = design_ddbd(DDBDInput(n_stories=4, masses=(100000.,) * 4,
                                 heights=(3., 6., 9., 12.),
                                 target_drift=0.02, mu_target=2.0))
    high = design_ddbd(DDBDInput(n_stories=4, masses=(100000.,) * 4,
                                 heights=(3., 6., 9., 12.),
                                 target_drift=0.02, mu_target=4.0))
    assert high.xi_eq > base.xi_eq


def test_ddbd_sum_Fi_equals_Vb():
    res = design_ddbd(_4story_frame())
    assert abs(sum(res.Fi) - res.Vb) / res.Vb < 0.01


def test_ddbd_invalid_inputs_raise():
    with pytest.raises(ValueError):
        design_ddbd(DDBDInput(n_stories=4, masses=(100.,) * 3,
                              heights=(3., 6., 9.), target_drift=0.02))
    with pytest.raises(ValueError):
        design_ddbd(DDBDInput(n_stories=4, masses=(100.,) * 4,
                              heights=(3., 6., 9., 12.),
                              target_drift=0.10))
