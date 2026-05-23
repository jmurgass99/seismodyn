"""Tests headless del service layer."""
from __future__ import annotations
import numpy as np
import pytest

from dynamicsjm.services.analysis import (
    ShearBuildingInput, ModalSummary, compute_modal, run_ida,
)
from dynamicsjm.services.control import (
    TMDInput, design_tmd, ViscousDamperSpec, equivalent_damping_for_sdof,
)
from dynamicsjm.services.pbee import FragilityInput, lognormal_fragility


def test_modal_simple_3story():
    inp = ShearBuildingInput(n_stories=3, mass_per_floor=1000.0,
                              stiffness_per_floor=1e7, damping_ratio=0.05)
    res = compute_modal(inp)
    assert isinstance(res, ModalSummary)
    assert len(res.periods) == 3
    # Períodos en orden descendente (T1 > T2 > T3)
    assert res.periods[0] > res.periods[1] > res.periods[2]


def test_modal_with_heterogeneous_floors():
    inp = ShearBuildingInput(n_stories=3,
                              mass_per_floor=[1000, 800, 600],
                              stiffness_per_floor=[1e7, 8e6, 6e6],
                              damping_ratio=0.05)
    res = compute_modal(inp)
    assert len(res.periods) == 3
    assert res.total_mass == pytest.approx(2400.0, rel=0.01)


def test_run_ida_serial_smoke():
    inp = ShearBuildingInput(n_stories=2, mass_per_floor=1000.0,
                              stiffness_per_floor=1e7, damping_ratio=0.05)
    record = 0.3 * np.sin(2 * np.pi * 2 * np.arange(0, 5, 0.02))
    res = run_ida(inp, record, dt=0.02, pga_steps=[0.5, 1.0],
                   parallel=False)
    assert len(res.pga_steps) >= 1  # puede romper temprano por colapso
    assert all(d >= 0 for d in res.drift_max)


def test_tmd_design_den_hartog():
    inp = TMDInput(primary_mass=1000.0, primary_omega=10.0,
                    mass_ratio=0.02)
    d = design_tmd(inp)
    assert d.mass == pytest.approx(20.0)
    # Frecuencia óptima ~= 1/(1+mu) = 0.98
    assert d.optimal_freq_ratio == pytest.approx(1.0 / 1.02, rel=1e-3)
    assert d.stiffness > 0 and d.damping > 0


def test_equivalent_damping_linear():
    spec = ViscousDamperSpec(C=2000.0, alpha=1.0)
    xi = equivalent_damping_for_sdof(spec, m=1000.0, omega=10.0, u0=0.05)
    assert xi == pytest.approx(2000.0 / (2 * 1000.0 * 10.0))


def test_fragility_monotonic_increasing():
    inp = FragilityInput(median_intensity=1.0, beta=0.4,
                          intensities=[0.5, 1.0, 1.5, 2.0])
    curve = lognormal_fragility(inp)
    # Probabilidades monotonicas crecientes
    for i in range(1, len(curve.probabilities)):
        assert curve.probabilities[i] > curve.probabilities[i-1]
