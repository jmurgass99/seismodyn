"""Tests headless del solver de amortiguadores."""
from __future__ import annotations

import numpy as np
import pytest

from dynamicsjm.analysis.dampers import (
    ViscousDamper,
    assemble_damper_forces,
    equivalent_damping_ratio,
)


def test_linear_damper_force():
    d = ViscousDamper(dof_i=0, dof_j=1, C=1000.0, alpha=1.0)
    v = np.array([0.5, 1.5])  # dv = 1.0
    assert d.force(v) == pytest.approx(1000.0)


def test_nonlinear_damper_alpha_05():
    d = ViscousDamper(dof_i=0, dof_j=1, C=2000.0, alpha=0.5)
    v = np.array([0.0, 4.0])  # dv = 4
    assert d.force(v) == pytest.approx(2000.0 * 2.0)  # sqrt(4)=2


def test_zero_velocity_no_force():
    d = ViscousDamper(dof_i=0, dof_j=1, C=1000.0, alpha=0.6)
    v = np.array([1.0, 1.0])
    assert d.force(v) == 0.0


def test_damper_to_ground():
    d = ViscousDamper(dof_i=0, dof_j=None, C=500.0, alpha=1.0)
    v = np.array([2.0])
    # dv = 0 - 2 = -2 → F = 500 * sign(-2) * 2 = -1000
    assert d.force(v) == pytest.approx(-1000.0)


def test_assemble_forces_pair():
    d = ViscousDamper(dof_i=0, dof_j=1, C=1000.0, alpha=1.0)
    v = np.array([0.0, 1.0])
    f = assemble_damper_forces([d], v)
    # F = 1000; aplica -F en dof_i, +F en dof_j
    assert f[0] == pytest.approx(-1000.0)
    assert f[1] == pytest.approx(+1000.0)


def test_assemble_to_ground():
    d = ViscousDamper(dof_i=0, dof_j=None, C=500.0, alpha=1.0)
    v = np.array([2.0])
    f = assemble_damper_forces([d], v)
    assert f[0] == pytest.approx(1000.0)  # -(-1000) = +1000


def test_equivalent_damping_linear():
    xi = equivalent_damping_ratio(C=2000.0, alpha=1.0, m=1000.0, omega=10.0, u0=0.05)
    expected = 2000.0 / (2.0 * 1000.0 * 10.0)
    assert xi == pytest.approx(expected)


def test_equivalent_damping_nonlinear_positive():
    xi = equivalent_damping_ratio(C=2000.0, alpha=0.5, m=1000.0, omega=10.0, u0=0.05)
    assert xi > 0
