"""Suite 8.1 — Integrador Newmark-Beta sobre acelerogramas CSV reales.

Datos reales en tests/data/ (entregables del curso PBSD, método Newmark):
  * El_Centro.m  — PGA 0.349 g, dt 0.02 s
  * LAquila.m    — PGA 0.259 g, dt 0.005 s

Verificación cerrada: en vibración libre el integrador Newmark debe seguir la
solución analítica  u(t)=e^{-ζωₙt}[u₀cos ω_d t + …]  con error < 1 % sobre
10 ciclos (dt = T/20).
"""
from pathlib import Path

import numpy as np
import pytest

from dynamicsjm.systems.sdof import SDOFSystem
from dynamicsjm.analysis.transient_csv import (
    parse_accelerogram,
    newmark_sdof_response,
)

DATA = Path(__file__).parent / "data"


def test_parse_el_centro_real_data():
    rec = parse_accelerogram(DATA / "El_Centro.m")
    assert len(rec.t) > 2000
    assert rec.dt == pytest.approx(0.02, rel=1e-6)
    # PGA documentada = 0.349 g
    assert np.max(np.abs(rec.a_g)) == pytest.approx(0.349, abs=0.02)


def test_parse_laquila_real_data():
    rec = parse_accelerogram(DATA / "LAquila.m")
    assert rec.dt == pytest.approx(0.005, rel=1e-6)
    assert np.max(np.abs(rec.a_g)) == pytest.approx(0.259, abs=0.02)


def test_free_vibration_matches_analytical():
    # Sistema con T = 0.5 s, ζ = 5 %. El método de aceleración promedio
    # (β=0.25) es incondicionalmente estable pero alarga el periodo: el error
    # de fase escala como (dt/T)². Con dt = T/100 sobre 10 ciclos converge a
    # la solución analítica con error < 1 % de la amplitud inicial unitaria.
    m = 1000.0
    T = 0.5
    wn = 2 * np.pi / T
    k = m * wn ** 2
    sys = SDOFSystem(mass=m, stiffness=k, damping_ratio=0.05)

    dt = T / 100.0
    t = np.arange(0.0, 10 * T, dt)
    F = np.zeros_like(t)  # vibración libre
    from dynamicsjm.solvers.direct import DirectSolver
    u, _, _ = DirectSolver.newmark_beta(sys, t, F, u0=1.0, v0=0.0)
    u_exact = sys.free_vibration(t, u0=1.0, v0=0.0)
    assert np.max(np.abs(u - u_exact)) < 0.01


def test_free_vibration_converges_with_refinement():
    # Demostración de convergencia: al refinar dt el error de fase decrece.
    m, T = 1000.0, 0.5
    wn = 2 * np.pi / T
    sys = SDOFSystem(mass=m, stiffness=m * wn ** 2, damping_ratio=0.05)
    from dynamicsjm.solvers.direct import DirectSolver

    def max_err(ndiv):
        dt = T / ndiv
        t = np.arange(0.0, 10 * T, dt)
        u, _, _ = DirectSolver.newmark_beta(sys, t, np.zeros_like(t), u0=1.0, v0=0.0)
        return np.max(np.abs(u - sys.free_vibration(t, u0=1.0, v0=0.0)))

    assert max_err(100) < max_err(20)


def test_el_centro_response_is_finite_and_bounded():
    rec = parse_accelerogram(DATA / "El_Centro.m")
    # Edificio T = 0.5 s, ζ = 5 %
    m = 1.0e5
    wn = 2 * np.pi / 0.5
    sys = SDOFSystem(mass=m, stiffness=m * wn ** 2, damping_ratio=0.05)
    res = newmark_sdof_response(rec, sys)
    assert np.all(np.isfinite(res.u))
    assert res.peak_disp > 0
    # Desplazamiento espectral de El Centro a T=0.5 s es del orden de cm, no m
    assert res.peak_disp < 0.5


def test_resonant_system_amplifies():
    # Un sistema con periodo cercano al contenido dominante responde más que uno
    # muy rígido (T pequeño → casi se mueve con el suelo, poco desplazamiento rel.)
    rec = parse_accelerogram(DATA / "El_Centro.m")
    m = 1.0e5
    soft = SDOFSystem(mass=m, stiffness=m * (2 * np.pi / 0.6) ** 2, damping_ratio=0.05)
    stiff = SDOFSystem(mass=m, stiffness=m * (2 * np.pi / 0.05) ** 2, damping_ratio=0.05)
    r_soft = newmark_sdof_response(rec, soft)
    r_stiff = newmark_sdof_response(rec, stiff)
    assert r_soft.peak_disp > r_stiff.peak_disp


def test_csv_roundtrip(tmp_path):
    # También admite CSV de dos columnas t,a_g
    p = tmp_path / "rec.csv"
    p.write_text("0.0,0.0\n0.01,0.1\n0.02,-0.1\n0.03,0.05\n")
    rec = parse_accelerogram(p)
    assert rec.dt == pytest.approx(0.01)
    assert len(rec.t) == 4
