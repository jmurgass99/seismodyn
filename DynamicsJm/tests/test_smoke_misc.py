"""Smoke tests baratos que ejercitan superficie publica.

Objetivo: cubrir branches simples y constructores que de otra forma
quedarian sin medir. Mantener cada test < 100ms.
"""
from __future__ import annotations

import numpy as np
import pytest


def test_import_package():
    import dynamicsjm

    assert hasattr(dynamicsjm, "__file__")


def test_import_services_namespace():
    from dynamicsjm import services  # noqa: F401
    from dynamicsjm.services import analysis, control, pbee  # noqa: F401


def test_import_jobs_namespace():
    from dynamicsjm import jobs  # noqa: F401


def test_building_generator_callable():
    from dynamicsjm.systems.generators import BuildingGenerator

    b = BuildingGenerator.create_shear_building(
        n_stories=2,
        mass_per_floor=1000.0,
        stiffness_per_floor=1e7,
        damping_ratio=0.05,
    )
    assert b is not None


def test_viscous_damper_constructor():
    from dynamicsjm.analysis.dampers import ViscousDamper

    d = ViscousDamper(dof_i=0, dof_j=1, C=1000.0, alpha=0.5)
    assert d.C == 1000.0 and d.alpha == 0.5


def test_mrsa_module_importable():
    from dynamicsjm.analysis import mrsa  # noqa: F401


def test_ida_module_importable():
    from dynamicsjm.analysis import ida  # noqa: F401


def test_lognormal_fragility_smoke():
    from dynamicsjm.services.pbee import FragilityInput, lognormal_fragility

    curve = lognormal_fragility(
        FragilityInput(
            median_intensity=1.0, beta=0.5, intensities=[0.5, 1.0, 2.0]
        )
    )
    assert len(curve.probabilities) == 3
    assert 0 < curve.probabilities[0] < curve.probabilities[-1] < 1


def test_compute_modal_returns_descending_periods():
    from dynamicsjm.services.analysis import ShearBuildingInput, compute_modal

    res = compute_modal(
        ShearBuildingInput(
            n_stories=4,
            mass_per_floor=1000.0,
            stiffness_per_floor=1e7,
            damping_ratio=0.05,
        )
    )
    assert all(
        res.periods[i] > res.periods[i + 1] for i in range(len(res.periods) - 1)
    )


def test_design_tmd_basic_proportions():
    from dynamicsjm.services.control import TMDInput, design_tmd

    d = design_tmd(
        TMDInput(primary_mass=1e4, primary_omega=10.0, mass_ratio=0.03)
    )
    assert d.mass == pytest.approx(0.03 * 1e4)
    assert 0.9 < d.optimal_freq_ratio < 1.0


@pytest.mark.slow
def test_run_ida_serial_smoke():
    from dynamicsjm.services.analysis import ShearBuildingInput, run_ida

    inp = ShearBuildingInput(
        n_stories=2,
        mass_per_floor=1000.0,
        stiffness_per_floor=1e7,
        damping_ratio=0.05,
    )
    record = 0.2 * np.sin(2 * np.pi * 2 * np.arange(0, 4, 0.02))
    res = run_ida(
        inp, record, dt=0.02, pga_steps=[0.5, 1.0], parallel=False
    )
    assert len(res.pga_steps) == 2
