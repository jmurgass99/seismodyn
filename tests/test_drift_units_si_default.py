# -*- coding: utf-8 -*-
"""Las derivas por defecto se calculan con alturas en METROS, como el resto del paquete.

Hasta 2026-11-01 ``DynamicResults.story_drifts`` tomaba 3000 por piso («3 m en mm»)
mientras los desplazamientos del solver están en m: deriva = u/3000 en vez de u/3,
mil veces menor. Lo sufrían todos los llamadores que no pasan alturas (MultiRecordIDA,
run_parallel, services.run_ida, CostOptimizer, StructuralOptimizer): un edificio con
deriva real del 5 % se reportaba con 0,005 % y nunca «colapsaba».
"""
from __future__ import annotations

import numpy as np
import pytest

from seismodyn import BuildingGenerator
from seismodyn.analysis.ida import IncrementalDynamicAnalysis
from seismodyn.analysis.results import DynamicResults


def test_default_heights_are_metres():
    system = BuildingGenerator.create_shear_building(3, 20_000.0, 2.5e7)
    t = np.array([0.0, 0.01])
    u = np.array([[0.0, 0.0, 0.0], [0.03, 0.06, 0.09]])     # 30 mm por piso de 3 m → 1 %
    res = DynamicResults(t, u, np.zeros_like(u), np.zeros_like(u), system)
    drifts = res.story_drifts()
    assert drifts[1] == pytest.approx([0.01, 0.01, 0.01])
    assert res.get_max_summary()["max_drift"] == pytest.approx(0.01)
    assert np.allclose(res.story_drifts(), res.story_drifts(np.full(3, 3.0)))


def test_ida_detects_collapse_without_explicit_heights():
    """Con el defecto antiguo la deriva salía 1e-3 veces menor y el IDA nunca cortaba."""
    system = BuildingGenerator.create_shear_building(2, 20_000.0, 2.0e6, 0.05)   # T1 ≈ 1,0 s, flexible
    dt = 0.02
    t = np.arange(0.0, 10.0, dt)
    record = 9.81 * np.sin(2 * np.pi * t / 1.0)   # armónico en resonancia, PGA 1 g
    ida = IncrementalDynamicAnalysis(system, record, dt)
    data_default = ida.run([0.1, 0.3, 0.6, 1.0, 1.5])
    data_metres = IncrementalDynamicAnalysis(system, record, dt).run([0.1, 0.3, 0.6, 1.0, 1.5], heights=np.full(2, 3.0))
    assert np.allclose(data_default["drift_array"], data_metres["drift_array"])
    assert data_default["drift_array"].max() > 0.04          # colapso numérico detectado
    assert len(data_default["pga_array"]) < 5                # y el barrido se detuvo
