"""Tests FPS + TMD + Floor spectra."""
import numpy as np
import pytest

from dynamicsjm.systems.fps_isolator import FPSInput, evaluate_fps
from dynamicsjm.systems.tmd import TMDInput, design_tmd
from dynamicsjm.analysis.floor_spectra import (
    FloorSpectrumInput, compute_floor_spectrum,
)


class TestFPS:
    def test_T_eff_consistente(self):
        r = evaluate_fps(FPSInput(W_kN=1000, radius_curvature_m=3.0,
                                    mu_friction=0.06, design_displacement_m=0.2))
        assert 2.0 < r.T_eff_s < 4.0

    def test_invalido(self):
        with pytest.raises(ValueError):
            evaluate_fps(FPSInput(W_kN=-1, radius_curvature_m=3))


class TestTMD:
    def test_den_hartog(self):
        r = design_tmd(TMDInput(M_main_kg=100_000, K_main_N_per_m=1e7,
                                  mass_ratio=0.02, target="harmonic"))
        assert r.m_TMD_kg == 2_000
        assert r.xi_TMD_optimal > 0

    def test_seismic(self):
        r = design_tmd(TMDInput(M_main_kg=100_000, K_main_N_per_m=1e7,
                                  mass_ratio=0.03, target="seismic"))
        # Seismic damping > harmonic damping
        h = design_tmd(TMDInput(M_main_kg=100_000, K_main_N_per_m=1e7,
                                  mass_ratio=0.03, target="harmonic"))
        assert r.xi_TMD_optimal > h.xi_TMD_optimal

    def test_invalido(self):
        with pytest.raises(ValueError):
            design_tmd(TMDInput(M_main_kg=0, K_main_N_per_m=1e7))


class TestFloorSpectra:
    def test_smoke(self):
        rng = np.random.default_rng(0)
        a = rng.normal(scale=0.5, size=2000)
        r = compute_floor_spectrum(FloorSpectrumInput(
            floor_acceleration=a, dt_s=0.01,
            periods=np.linspace(0.1, 2.0, 8),
        ))
        assert r.Sa.shape == (8,)
        assert r.PFA > 0
