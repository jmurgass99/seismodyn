"""
test_golden_structural_dynamics.py — Golden Tests para DynamicsJm
=================================================================
Verificaciones analíticas contra dinámica estructural clásica:

1. Golden 1: Vibración libre amortiguada y decrecimiento logarítmico exacto.
   Fuente: Chopra, Dynamics of Structures 5th Ed., Section 2.2 & Eq. 2.2.10
2. Golden 2: Matriz de correlación modal cruzada CQC según Der Kiureghian (1981).
   Fuente: Der Kiureghian (1981) / ASCE 7-22 Section 12.9.1.2 / Chopra Eq. 13.7.5
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from dynamicsjm.systems.sdof import SDOFSystem


class TestGoldenStructuralDynamics:
    """Golden tests con fuentes canónicas de dinámica estructural."""

    def test_golden_1_damped_free_vibration_and_logarithmic_decrement(self):
        """Golden Test 1: Vibración libre amortiguada y decremento logarítmico analítico.

        Fuente: Chopra, Dynamics of Structures 5th Ed., Section 2.2 & Eq. 2.2.10

        Derivación analítica:
        - Sistema SDOF: Masa m = 1000 kg, Rigidez k = 4.0e5 N/m, Amortiguamiento zeta = 0.05.
        - Frecuencia circular natural:
          omega_n = sqrt(k / m) = sqrt(400000 / 1000) = 20.0 rad/s.
        - Periodo natural:
          Tn = 2*pi / omega_n = 2*pi / 20.0 = 0.314159 s.
        - Frecuencia circular amortiguada:
          omega_d = omega_n * sqrt(1 - zeta^2) = 20.0 * sqrt(1 - 0.0025) = 19.974984 rad/s.
        - Periodo amortiguado:
          Td = 2*pi / omega_d = 0.314553 s.
        - Desplazamiento inicial u0 = 0.02 m (20 mm), velocidad inicial v0 = 0.
        - En t = 1 * Td, el desplazamiento pico teórico es:
          u(Td) = u0 * exp(-zeta * omega_n * Td)
          u(Td) = 0.02 * exp(-0.05 * 20.0 * 0.314553) = 0.02 * exp(-0.314553) = 0.014603 m.
        - Decremento logarítmico teórico:
          delta = 2 * pi * zeta / sqrt(1 - zeta^2) = 2 * pi * 0.05 / sqrt(0.9975) = 0.314553.
          delta_calc = ln(u0 / u(Td)) = ln(0.02 / 0.014603) = 0.314553.
        """
        sys = SDOFSystem(mass=1000.0, stiffness=4.0e5, damping_ratio=0.05)

        assert sys.omega_n == pytest.approx(20.0, rel=1e-5)
        assert sys.period_n == pytest.approx(math.pi / 10.0, rel=1e-5)
        assert sys.omega_d == pytest.approx(20.0 * math.sqrt(1.0 - 0.0025), rel=1e-5)

        Td = sys.period_d
        t_arr = np.array([0.0, Td])
        u_arr = sys.free_vibration(t_arr, u0=0.02, v0=0.0)

        u0_calc = u_arr[0]
        u1_calc = u_arr[1]

        expected_u1 = 0.02 * math.exp(-0.05 * 20.0 * Td)
        assert u0_calc == pytest.approx(0.02, rel=1e-5)
        assert u1_calc == pytest.approx(expected_u1, rel=1e-4)

        delta_exact = (2.0 * math.pi * 0.05) / math.sqrt(1.0 - 0.05**2)
        delta_sim = math.log(u0_calc / u1_calc)
        assert delta_sim == pytest.approx(delta_exact, rel=1e-4)

    def test_golden_2_cqc_modal_cross_correlation_factor(self):
        """Golden Test 2: Coeficiente de correlación modal cruzada CQC según Der Kiureghian.

        Fuente: Der Kiureghian (1981) / ASCE 7-22 Section 12.9.1.2 / Chopra Eq. 13.7.5

        Derivación analítica:
        - Para dos modos i y j con amortiguamiento constante zeta = 0.05:
          r = omega_i / omega_j = Ti / Tj.
          rho_ij = [ 8 * zeta^2 * (1 + r) * r^(1.5) ] / [ (1 - r^2)^2 + 4 * zeta^2 * r * (1 + r)^2 ]

        - Caso 1: Modos idénticos (r = 1.0) -> rho_11 = [ 8 * 0.0025 * 2.0 * 1.0 ] / [ 0 + 4 * 0.0025 * 1.0 * 4.0 ] = 0.040 / 0.040 = 1.0000.
        - Caso 2: Modos cercanos (T1 = 0.50 s, T2 = 0.55 s -> r = 0.50 / 0.55 = 0.909091):
          Numerador = 8 * 0.0025 * (1 + 0.909091) * (0.909091^1.5) = 0.020 * 1.909091 * 0.86682 = 0.03310
          Denominador = (1 - 0.909091^2)^2 + 4 * 0.0025 * 0.909091 * (1.909091^2)
                      = (1 - 0.826446)^2 + 0.010 * 0.909091 * 3.644628
                      = (0.173554)^2 + 0.033133 = 0.030121 + 0.033133 = 0.063254
          rho_12 = 0.03310 / 0.063254 = 0.5233.
        """
        def cqc_rho(r: float, zeta: float = 0.05) -> float:
            num = 8.0 * (zeta**2) * (1.0 + r) * (r**1.5)
            den = ((1.0 - r**2)**2) + 4.0 * (zeta**2) * r * ((1.0 + r)**2)
            return num / den

        assert cqc_rho(1.0, zeta=0.05) == pytest.approx(1.0, rel=1e-5)

        r_close = 0.50 / 0.55
        rho_close = cqc_rho(r_close, zeta=0.05)
        assert rho_close == pytest.approx(0.5233, rel=1e-3)
        assert 0.0 < rho_close < 1.0
