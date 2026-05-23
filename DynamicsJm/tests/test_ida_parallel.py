"""Smoke test de IDA paralelo.

Solo verifica que el método existe y produce resultados sin crash. La
validación numérica fina está en el test serial.
"""
from __future__ import annotations

import numpy as np
import pytest

from dynamicsjm.analysis.ida import IncrementalDynamicAnalysis
from dynamicsjm.systems.mdof import MDOFSystem


def _build_minimal_ida() -> IncrementalDynamicAnalysis:
    dt = 0.02
    t = np.arange(0, 5, dt)
    # Ground accel normalizado (max ~1 m/s^2)
    ag = 0.3 * np.sin(2 * np.pi * 2 * t)
    M = np.array([[1000.0]])
    K = np.array([[1e6]])
    C = np.array([[1000.0]])
    system = MDOFSystem(mass_matrix=M, stiffness_matrix=K, damping_matrix=C)
    return IncrementalDynamicAnalysis(system=system, record_accel=ag, dt=dt)


def test_solve_single_pga_returns_dict():
    ida = _build_minimal_ida()
    res = ida._solve_single_pga(0.5)
    assert "pga" in res and "drift_max" in res and "collapsed" in res
    assert res["pga"] == pytest.approx(0.5)


def test_run_parallel_returns_results():
    ida = _build_minimal_ida()
    results = ida.run_parallel([0.5, 1.0, 1.5], n_workers=2)
    assert len(results) == 3
    assert all("pga" in r for r in results)
    assert all("drift_max" in r for r in results)
    pgas = [r["pga"] for r in results]
    assert pgas == sorted(pgas)
