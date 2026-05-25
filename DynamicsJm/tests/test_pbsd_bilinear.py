"""Suite 1.1 — Bilinealización de capacidad por igual energía (fachada PBSD).

Reutiliza el algoritmo equal-energy ya existente en `analysis.pushover`
(`_bilinearize_equal_energy`, EC8 Annex B). Verificación cerrada: la energía
(área) bajo la idealización elasto-plástica iguala la de la curva real, y una
curva ya elasto-plástica recupera su punto de fluencia exacto.
"""
import numpy as np
import pytest

from dynamicsjm.analysis.pbsd import bilinearize_capacity


def _epp_curve(Fy=1000.0, Dy=0.02, Du=0.10):
    """Curva elasto-plástica perfecta con el codo de fluencia en un nodo exacto."""
    elastic = np.linspace(0.0, Dy, 5)            # incluye D = Dy exactamente
    plastic = np.linspace(Dy, Du, 6)[1:]         # meseta hasta Du
    D = np.concatenate([elastic, plastic])
    k = Fy / Dy
    F = np.minimum(k * D, Fy)
    return D, F


def test_recovers_yield_point_of_epp_curve():
    D, F = _epp_curve(Fy=1000.0, Dy=0.02, Du=0.10)
    b = bilinearize_capacity(D, F)
    assert b.Fy == pytest.approx(1000.0, rel=1e-6)
    assert b.Dy == pytest.approx(0.02, rel=1e-3)


def test_elastic_stiffness_and_ductility():
    D, F = _epp_curve(Fy=1000.0, Dy=0.02, Du=0.10)
    b = bilinearize_capacity(D, F)
    assert b.ke == pytest.approx(b.Fy / b.Dy, rel=1e-9)
    assert b.mu == pytest.approx(0.10 / 0.02, rel=1e-3)  # = 5
    assert b.kp == pytest.approx(0.0, abs=1e-9)           # EC8 N2 → perfectamente plástico


def test_equal_energy_property():
    # Área bajo la idealización EPP = área bajo la curva real.
    D, F = _epp_curve(Fy=1200.0, Dy=0.015, Du=0.09)
    b = bilinearize_capacity(D, F)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    area_real = float(trapz(F, D))
    Du = float(D[-1])
    area_bilinear = b.Fy * (Du - b.Dy / 2.0)
    assert area_bilinear == pytest.approx(area_real, rel=1e-6)


def test_rejects_too_short_curve():
    with pytest.raises(ValueError):
        bilinearize_capacity([0.0, 0.1], [0.0, 100.0])
