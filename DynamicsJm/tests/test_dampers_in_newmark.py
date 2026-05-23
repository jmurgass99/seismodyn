"""Valida la integración de dampers en Newmark serial."""
from __future__ import annotations
import numpy as np
import pytest

from dynamicsjm.analysis.dampers import ViscousDamper


def test_newmark_with_dampers_reduces_response():
    """Con damper viscoso lineal la respuesta debe ser menor que sin damper."""
    from dynamicsjm.solvers.direct import solve_mdof_newmark
    from dynamicsjm.systems.generators import BuildingGenerator

    building = BuildingGenerator.create_shear_building(
        n_stories=2, mass_per_floor=1000.0,
        stiffness_per_floor=1e7, damping_ratio=0.02,
    )
    dt = 0.01
    t = np.arange(0, 5, dt)
    F = np.zeros((len(t), 2))
    F[:50, 1] = 5e4  # 0.5s de pulso en el techo

    res_no = solve_mdof_newmark(building, t, F)
    u_no = res_no["u"]

    # C ~25% del crítico (2*m*omega ~ 2e5). Mayores valores requieren
    # tratamiento implícito del damper en el K_hat, no soportado en este
    # esquema lineal-equivalente.
    damper = ViscousDamper(dof_i=0, dof_j=1, C=5e4, alpha=1.0)
    res_yes = solve_mdof_newmark(building, t, F, dampers=[damper])
    u_yes = res_yes["u"]

    max_no = float(np.abs(u_no).max())
    max_yes = float(np.abs(u_yes).max())
    assert max_yes < max_no, f"max sin damper {max_no:.4f}, con damper {max_yes:.4f}"


def test_newmark_without_dampers_unchanged():
    """Sin `dampers`, el resultado es idéntico al de la versión previa."""
    from dynamicsjm.solvers.direct import solve_mdof_newmark
    from dynamicsjm.systems.generators import BuildingGenerator

    building = BuildingGenerator.create_shear_building(
        n_stories=2, mass_per_floor=1000.0,
        stiffness_per_floor=1e7, damping_ratio=0.02,
    )
    dt = 0.01
    t = np.arange(0, 2, dt)
    F = np.zeros((len(t), 2))
    F[:20, 1] = 1e4

    res_a = solve_mdof_newmark(building, t, F)
    res_b = solve_mdof_newmark(building, t, F, dampers=None)
    res_c = solve_mdof_newmark(building, t, F, dampers=[])
    assert np.allclose(res_a["u"], res_b["u"])
    assert np.allclose(res_a["u"], res_c["u"])
