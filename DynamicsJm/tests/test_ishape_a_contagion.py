# -*- coding: utf-8 -*-
"""test_ishape_a_contagion.py — Caracterización del contagio de la fórmula de área IShape en DynamicsJm.

DOCUMENTACIÓN DE CONTAGIO (AG29 - A1):
======================================
`dynamicsjm.sections.calculator.IShape.section(b_f, t_f, h, t_w)` calcula:
    A = 2 * (b_f * t_f) + t_w * (h - 2 * t_f)
Omitiendo los acuerdos de raíz r (fillets).

ALCANCE EN DynamicsJm:
----------------------
Para un perfil con dimensiones nominales de IPE 300 (b_f=0.150 m, t_f=0.0107 m, h=0.300 m, t_w=0.0071 m):
    A_calculada = 0.00518806 m2 (51.8806 cm2)
Frente al área real de la norma europea EN 10365:
    A_en10365   = 0.005381 m2 (53.81 cm2)

En cálculos de dinámica estructural, la masa distribuida por unidad de longitud
    m = rho * A
se subestima en un 3.59%, lo que a su vez incrementa artificialmente las frecuencias
propias de vibración de vigas (omega = sqrt(k/m) ~ +1.8% de sobreestimación de frecuencia natural).
"""
from __future__ import annotations

import math
import pytest
from dynamicsjm.sections.calculator import IShape


class TestIShapeAContagionDynamicsJm:
    @pytest.mark.characterization
    def test_dynamicsjm_ishape_area_underestimates_en10365(self) -> None:
        """Caracterización: verifica que DynamicsJm IShape.section calcula 51.88 cm2 omitiendo acuerdos de raíz."""
        # Dimensiones IPE 300 en metros
        b_f = 0.150
        t_f = 0.0107
        h = 0.300
        t_w = 0.0071

        props = IShape.section(b_f=b_f, t_f=t_f, h=h, t_w=t_w)
        A_m2 = props.A
        A_cm2 = A_m2 * 1e4

        assert pytest.approx(A_cm2, rel=1e-4) == 51.8806

        A_tabulated_cm2 = 53.81
        delta_pct = ((A_cm2 - A_tabulated_cm2) / A_tabulated_cm2) * 100.0
        assert pytest.approx(delta_pct, rel=1e-2) == -3.59

        # Impacto en frecuencia natural de viga biapoyada (omega = pi^2 * sqrt(EI / (rho * A * L^4)))
        # ratio omega_calc / omega_real = sqrt(A_real / A_calc)
        omega_ratio = math.sqrt(A_tabulated_cm2 / A_cm2)
        assert pytest.approx(omega_ratio, rel=1e-3) == 1.0184  # +1.84% frecuencia sobreestimada
