"""Tests del análisis pushover N2 (EC8 Annex B)."""
from __future__ import annotations
import numpy as np
import pytest

from dynamicsjm.analysis.pushover import (
    CapacityCurve, PushoverN2Input, analyze_pushover_n2,
)


def _ec8_sa(ag=3.0, Tc=0.6, TD=2.0):
    def Sa(T):
        T = max(T, 1e-6)
        if T <= 0.15:
            return ag * (1 + T/0.15 * 1.5)
        if T <= Tc:
            return ag * 2.5
        if T <= TD:
            return ag * 2.5 * (Tc / T)
        return ag * 2.5 * (Tc * TD / T**2)
    return Sa


def _make_4story_curve():
    # Curva pushover típica edificio 4 pisos: elastic up to 30mm, plastic
    d = np.linspace(0, 0.180, 30)
    F = np.where(d < 0.030, d * (600e3 / 0.030), 600e3 + (d - 0.030) * 0.05 * (600e3 / 0.030))
    return CapacityCurve(
        displacements_m=tuple(float(x) for x in d),
        base_shears_N=tuple(float(x) for x in F),
    )


def test_pushover_n2_basic_output():
    inp = PushoverN2Input(
        capacity_curve=_make_4story_curve(),
        mode_shape=(0.25, 0.50, 0.75, 1.00),
        masses=(117e3, 117e3, 117e3, 102e3),
        Sa_spectrum=_ec8_sa(ag=3.0, Tc=0.6),
        Tc=0.6,
    )
    res = analyze_pushover_n2(inp)
    assert res.sdof.Gamma > 1.0    # Γ típicamente ~1.3
    assert res.sdof.T_star > 0
    assert res.d_t > 0
    assert res.d_t_star > 0


def test_pushover_n2_capacity_check_pass():
    """Curva con mucha capacidad: capacity_OK = True."""
    inp = PushoverN2Input(
        capacity_curve=_make_4story_curve(),
        mode_shape=(0.25, 0.50, 0.75, 1.00),
        masses=(117e3, 117e3, 117e3, 102e3),
        Sa_spectrum=_ec8_sa(ag=1.0, Tc=0.6),  # demanda baja
        Tc=0.6,
    )
    res = analyze_pushover_n2(inp)
    assert res.capacity_OK


def test_pushover_n2_capacity_check_fail():
    """Demanda muy alta: capacity_OK = False."""
    inp = PushoverN2Input(
        capacity_curve=_make_4story_curve(),
        mode_shape=(0.25, 0.50, 0.75, 1.00),
        masses=(117e3, 117e3, 117e3, 102e3),
        Sa_spectrum=_ec8_sa(ag=15.0, Tc=0.6),  # demanda extrema
        Tc=0.6,
    )
    res = analyze_pushover_n2(inp)
    assert not res.capacity_OK


def test_pushover_n2_short_period_correction():
    """T* < Tc activa corrección short-period."""
    # Curva muy rígida → T* corto
    d = np.linspace(0, 0.050, 20)
    F = np.where(d < 0.005, d * (2000e3 / 0.005), 2000e3 + (d - 0.005) * 0.05 * (2000e3 / 0.005))
    curve = CapacityCurve(
        displacements_m=tuple(float(x) for x in d),
        base_shears_N=tuple(float(x) for x in F),
    )
    inp = PushoverN2Input(
        capacity_curve=curve,
        mode_shape=(0.25, 0.50, 0.75, 1.00),
        masses=(50e3, 50e3, 50e3, 40e3),
        Sa_spectrum=_ec8_sa(ag=5.0, Tc=0.6),
        Tc=0.6,
    )
    res = analyze_pushover_n2(inp)
    # T* < Tc esperado para sistema muy rígido
    if res.sdof.T_star < 0.6:
        assert res.is_short_period


def test_pushover_n2_invalid_inputs_raise():
    with pytest.raises(ValueError):
        CapacityCurve(displacements_m=(0., 0.01), base_shears_N=(0., 100.))
    with pytest.raises(ValueError):
        CapacityCurve(displacements_m=(0., 0.02, 0.01), base_shears_N=(0., 100., 50.))
    with pytest.raises(ValueError):
        analyze_pushover_n2(PushoverN2Input(
            capacity_curve=_make_4story_curve(),
            mode_shape=(0.25, 1.0),   # mismatch
            masses=(100e3, 100e3, 100e3, 100e3),
            Sa_spectrum=_ec8_sa(),
            Tc=0.6,
        ))


def test_pushover_n2_gamma_correct_for_linear_shape():
    """Para forma lineal y masas iguales, Γ debe ser conocido analíticamente.

    Γ = Σ(mi·φi) / Σ(mi·φi²) — para φ = (0.25,0.5,0.75,1.0), m igual:
    num = 2.5, denom = 1.875 → Γ = 4/3 ≈ 1.333
    """
    inp = PushoverN2Input(
        capacity_curve=_make_4story_curve(),
        mode_shape=(0.25, 0.50, 0.75, 1.00),
        masses=(100e3,)*4,
        Sa_spectrum=_ec8_sa(),
        Tc=0.6,
    )
    res = analyze_pushover_n2(inp)
    assert abs(res.sdof.Gamma - 4/3) < 0.01
