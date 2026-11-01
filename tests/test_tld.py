"""Tests TLD."""
import pytest

from seismodyn.systems.tld import TLDInput, design_tld


def test_disena_profundidad_finita():
    # f baja con L moderado: rango físico del TLD shallow water.
    # f_max ≈ (1/2π)·√(g/L); para L=10 → f_max ≈ 0.16 Hz.
    r = design_tld(TLDInput(f_target_Hz=0.10, tank_length_m=10.0))
    assert r.liquid_depth_m > 0
    assert r.liquid_depth_m <= 50.0  # finito


def test_resultado_devuelve_masa_y_xi():
    r = design_tld(TLDInput(f_target_Hz=0.10, tank_length_m=10.0,
                              mass_ratio=0.03, M_main_kg=100_000))
    assert r.liquid_mass_kg == 3000
    assert r.damping_eff > 0
    # Desde 5.6.1 se publica la frecuencia realmente obtenida con (L, h), no el objetivo copiado.
    assert r.f_TLD_Hz == pytest.approx(0.10, rel=1e-9)
