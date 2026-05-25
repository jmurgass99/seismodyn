"""Tests para la fachada de diseño basado en desempeño (PBSD)."""
from __future__ import annotations
import pytest
import numpy as np

from dynamicsjm.analysis.pbsd import PerformanceBasedDesignFacade


def test_bilinearize_capacity_curve_basic():
    # Curva bilineal elastoplástica idealizada
    d = [0.0, 0.05, 0.10, 0.15, 0.20]
    f = [0.0, 100e3, 200e3, 200e3, 200e3]
    
    Dy, Fy, k = PerformanceBasedDesignFacade.bilinearize_capacity_curve(d, f)
    
    assert Fy == 200e3
    assert Dy > 0.0
    assert Dy < 0.20
    assert k == Fy / Dy


def test_pbsd_facade_n2_analysis():
    # Curva de capacidad simple MDOF
    d = [0.0, 0.02, 0.05, 0.10]
    f = [0.0, 150e3, 300e3, 400e3]
    mode = [0.5, 1.0]
    masses = [12000.0, 10000.0]
    
    # Espectro plano constante (1g = 9.81 m/s2)
    def flat_spectrum(T: float) -> float:
        return 9.81
        
    res = PerformanceBasedDesignFacade.run_n2_analysis(
        displacements_m=d,
        base_shears_N=f,
        mode_shape=mode,
        masses_kg=masses,
        Sa_spectrum_fn=flat_spectrum,
        Tc_s=0.60
    )
    
    assert res.sdof.Gamma > 1.0
    assert res.d_t > 0.0
    assert res.sdof.Fy_star == 400e3 / res.sdof.Gamma
    assert res.capacity_OK is True
