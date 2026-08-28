"""Tests for consolidated stick models in DynamicsJm."""
import pytest
from dynamicsjm.stick_models import shear_building_periods


def test_single_degree_of_freedom_period():
    # SDOF: m=1000 kg, k=1e6 N/m -> w = sqrt(k/m) = sqrt(1000) = 31.6227 rad/s -> T = 2*pi/w = 0.19869 s
    T = shear_building_periods(masses=[1000.0], stiffs=[1e6])
    assert len(T) == 1
    assert pytest.approx(T[0], rel=1e-3) == 0.19869


def test_multi_story_shear_building_periods():
    # 2-story building: m=[1000, 1000], k=[1e6, 1e6]
    T = shear_building_periods(masses=[1000.0, 1000.0], stiffs=[1e6, 1e6])
    assert len(T) == 2
    assert T[0] > T[1]  # Mode 1 > Mode 2
