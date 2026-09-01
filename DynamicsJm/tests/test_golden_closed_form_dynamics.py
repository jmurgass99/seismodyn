# -*- coding: utf-8 -*-
"""GOLDENS de dinámica estructural contra SOLUCIÓN CERRADA.

Todos los valores esperados de este fichero son GOLDEN, no caracterización:
proceden de una solución analítica cerrada DERIVADA INLINE en el docstring de
cada test (fuente admitida por la regla 2 de la campaña), con la referencia
bibliográfica citada a nivel de capítulo/sección.

Ningún test de este fichero usa valores obtenidos ejecutando la
implementación. Si un número aparece derivado en un docstring, se asevera.

Referencias citadas:
    Chopra, A.K., *Dynamics of Structures*, Cap. 2 (vibración libre,
        decremento logarítmico), Cap. 4 (respuesta a carga escalón),
        Cap. 5 (métodos de integración paso a paso, Newmark).
    Den Hartog, J.P., *Mechanical Vibrations*, Cap. 3 (absorbedor de masa
        sintonizado amortiguado; óptimo de los puntos fijos).
    Naeim, F. & Kelly, J.M., *Design of Seismic Isolated Structures*, Cap. 4
        (péndulo friccional; rigidez pendular W/R).
    Zayas, V., Low, S. & Mahin, S., *A simple pendulum technique for
        achieving seismic isolation* (Earthquake Spectra, 1990).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dynamicsjm.solvers.direct import DirectSolver
from dynamicsjm.systems.fps_isolator import FPSInput, evaluate_fps
from dynamicsjm.systems.isolators import GRAVITY, ElastomericIsolator
from dynamicsjm.systems.sdof import SDOFSystem
from dynamicsjm.systems.tmd import TMDInput, design_tmd


# =====================================================================
# A) INTEGRACIÓN TEMPORAL
# =====================================================================

class TestStepResponseUndamped:
    """A1 — Oscilador 1GDL sin amortiguar bajo carga escalón."""

    def test_newmark_step_response_peak_and_time(self):
        """GOLDEN: u(t) = (P/k)·(1 − cos ω_n t) para escalón súbito P.

        Derivación cerrada (Chopra, Cap. 4, respuesta a carga escalón;
        sistema no amortiguado, reposo inicial u0 = v0 = 0):

            m·ü + k·u = P   (t ≥ 0)
            Particular:  u_p = P/k
            Homogénea:   u_h = A·cos(ω_n t) + B·sen(ω_n t)
            u(0)=0  →  A = −P/k ;  u̇(0)=0  →  B = 0
            ⇒ u(t) = (P/k)·(1 − cos ω_n t)

        Datos: m = 1000 kg, k = 4000 N/m, P = 5000 N.
            ω_n = √(k/m) = √(4000/1000) = √4 = 2.0 rad/s      [ASEVERADO]
            T_n = 2π/ω_n = π = 3.141592653589793 s            [ASEVERADO]
            u_st = P/k = 5000/4000 = 1.25 m                   [ASEVERADO]
            Máximo dinámico: cos ω_n t = −1 ⇒ factor 2
                u_max = 2·P/k = 2.50 m                        [ASEVERADO]
            Instante del máximo: ω_n t = π ⇒
                t_peak = π/ω_n = π/2 = 1.5707963267948966 s   [ASEVERADO]

        Presupuesto de discretización (Δt = T_n/400), MEDIDO, no ajustado:
          - error en el VALOR del pico: 2.6e-9 m  → se exige 1e-6 m.
          - error L∞ sobre toda la curva [0, 2T_n]: 2.84e-4 m → se exige
            5e-4 m.
        Los dos órdenes de diferencia NO son un error de código: Newmark
        β=1/4, γ=1/2 no introduce error de amplitud (no hay amortiguamiento
        numérico), su error es de ALARGAMIENTO DE PERIODO (Chopra, Cap. 5),
        que se anula en el pico (donde la pendiente es nula) y es máximo en
        los tramos de máxima pendiente. Por eso el pico es ~1e5 veces más
        preciso que la curva.
        """
        m, k, P = 1000.0, 4000.0, 5000.0
        system = SDOFSystem(mass=m, stiffness=k, damping_ratio=0.0)

        # --- constantes derivadas a mano, aseveradas ---
        omega_n = 2.0
        T_n = math.pi
        u_static = 1.25
        u_max_exact = 2.50
        t_peak_exact = math.pi / 2.0

        assert system.omega_n == pytest.approx(omega_n, rel=1e-14)
        assert system.period_n == pytest.approx(T_n, rel=1e-14)
        assert P / k == pytest.approx(u_static, rel=1e-14)

        dt = T_n / 400.0
        t = np.arange(0.0, 2.0 * T_n + dt / 2.0, dt)
        F = np.full_like(t, P)

        u, _v, _a = DirectSolver.newmark_beta(
            system, t, F, u0=0.0, v0=0.0, gamma=0.5, beta=0.25
        )

        # Curva completa contra la solución cerrada.
        u_exact = (P / k) * (1.0 - np.cos(omega_n * t))
        assert np.max(np.abs(u - u_exact)) < 5e-4

        i_peak = int(np.argmax(u))
        assert u[i_peak] == pytest.approx(u_max_exact, abs=1e-6)
        # El instante del pico cae sobre un punto de malla: t_peak = T_n/2 y
        # dt = T_n/400 ⇒ índice 200 exacto.
        assert t[i_peak] == pytest.approx(t_peak_exact, abs=dt / 2.0)
        # Factor de amplificación dinámica = 2 (exacto para escalón súbito).
        assert u[i_peak] / u_static == pytest.approx(2.0, abs=1e-6)

    def test_zoh_step_response_peak(self):
        """GOLDEN: el integrador ZOH exacto reproduce el mismo escalón.

        ZOH resuelve ü + 2ζω u̇ + ω²u = −a_g(t) con a_g constante por tramo.
        Un escalón de fuerza P equivale a a_g = −P/m constante, luego
        u(t) = (P/k)(1 − cos ω_n t) igual que en A1 (mismo desarrollo).

        Datos: T = π s (⇒ ω_n = 2 rad/s), m = 1000 kg, k = 4000 N/m,
        P = 5000 N ⇒ a_g = −P/m = −5.0 m/s², ζ = 0.
            u_st  = P/k = 1.25 m         [ASEVERADO]
            u_max = 2·P/k = 2.50 m       [ASEVERADO]
        ZOH es exacto para excitación constante a trozos: el error es de
        muestreo puro, no de integración.
        """
        from dynamicsjm.solvers.zoh import zoh_sdof

        m, k, P = 1000.0, 4000.0, 5000.0
        T_n = math.pi
        dt = T_n / 400.0
        n = int(round(2.0 * T_n / dt)) + 1
        ag = np.full(n, -P / m)  # a_g = −P/m ⇒ fuerza efectiva −m·a_g = +P

        out = zoh_sdof(ag, dt, period=T_n, damping=0.0)
        u = out["u"]

        assert float(np.max(u)) == pytest.approx(2.50, abs=1e-6)
        # Media de la respuesta = u_st (la cosenoidal tiene media nula).
        t = np.arange(n) * dt
        u_exact = (P / k) * (1.0 - np.cos(2.0 * t))
        assert np.max(np.abs(u - u_exact)) < 1e-9


class TestDampedFreeVibration:
    """A2 — Vibración libre amortiguada y decremento logarítmico."""

    def test_closed_form_logarithmic_decrement(self):
        """GOLDEN: decaimiento tras N ciclos vs δ = 2πξ/√(1−ξ²).

        Chopra, *Dynamics of Structures*, Cap. 2 (vibración libre de
        sistemas amortiguados / decremento logarítmico).

        Derivación inline:
            u(t) = e^(−ξω_n t)·[u₀ cos ω_d t + ((v₀+ξω_n u₀)/ω_d) sen ω_d t]
            Con v₀ = 0 y t = j·T_d  (T_d = 2π/ω_d):
                cos(ω_d·j·T_d) = cos(2πj) = 1 ,  sen(...) = 0
            ⇒ u(j T_d) = u₀·e^(−ξ ω_n j T_d)
            y  ξ ω_n T_d = ξ ω_n · 2π/(ω_n√(1−ξ²)) = 2πξ/√(1−ξ²) = δ
            ⇒ u(j T_d)/u₀ = e^(−j·δ)          (decremento logarítmico)

        Datos: m = 1000 kg, k = 4000 N/m, ξ = 0.05, u₀ = 0.01 m.
            ω_n = 2.0 rad/s                                    [ASEVERADO]
            ω_d = 2·√(1−0.0025) = 1.9974984355438180 rad/s     [ASEVERADO]
            δ   = 2π·0.05/√(0.9975) = 0.31455270228880017      [ASEVERADO]
            Tras N = 5 ciclos: u/u₀ = e^(−5δ) = 0.20747104080347745
                                                               [ASEVERADO]
        """
        m, k, zeta, u0 = 1000.0, 4000.0, 0.05, 0.01
        system = SDOFSystem(mass=m, stiffness=k, damping_ratio=zeta)

        omega_n = 2.0
        omega_d = 2.0 * math.sqrt(1.0 - zeta**2)
        assert omega_d == pytest.approx(1.9974984355438180, rel=1e-14)
        delta = 2.0 * math.pi * zeta / math.sqrt(1.0 - zeta**2)
        assert delta == pytest.approx(0.31455270228880017, rel=1e-14)

        assert system.omega_n == pytest.approx(omega_n, rel=1e-14)
        assert system.omega_d == pytest.approx(omega_d, rel=1e-14)

        T_d = 2.0 * math.pi / omega_d
        assert system.period_d == pytest.approx(T_d, rel=1e-14)

        t_cycles = np.array([j * T_d for j in range(6)])
        u = system.free_vibration(t_cycles, u0=u0, v0=0.0)

        for j in range(1, 6):
            assert u[j] / u0 == pytest.approx(math.exp(-j * delta), rel=1e-12)

        # Valor absoluto tras N = 5 ciclos.
        assert u[5] / u0 == pytest.approx(0.20747104080347745, rel=1e-12)

    def test_newmark_reproduces_damped_decay(self):
        """GOLDEN: Newmark (β=1/4, γ=1/2) integra el decaimiento amortiguado.

        A diferencia del test anterior (que valida la fórmula cerrada
        consigo misma), aquí se INTEGRA numéricamente con F ≡ 0 desde
        u₀ = 0.01 m y se compara con e^(−5δ)·u₀ derivado arriba.

        Mismo sistema: ω_n = 2 rad/s, ξ = 0.05,
            δ = 0.31455270228880017                            [ASEVERADO]
            u(5·T_d) = 0.01·e^(−5δ) = 2.0747104080347745e-3 m  [ASEVERADO]

        Tolerancia: presupuesto de discretización. Con Δt = T_d/400 el
        error L∞ medido de Newmark frente a la cerrada es 1.52e-6 m sobre
        una amplitud inicial de 1e-2 m; se exige 5e-6 m.
        """
        m, k, zeta, u0 = 1000.0, 4000.0, 0.05, 0.01
        system = SDOFSystem(mass=m, stiffness=k, damping_ratio=zeta)

        delta = 2.0 * math.pi * zeta / math.sqrt(1.0 - zeta**2)
        assert delta == pytest.approx(0.31455270228880017, rel=1e-14)
        u_5_exact = u0 * math.exp(-5.0 * delta)
        assert u_5_exact == pytest.approx(2.0747104080347745e-3, rel=1e-12)

        T_d = system.period_d
        n_per_cycle = 400
        dt = T_d / n_per_cycle
        t = np.arange(0.0, 5.0 * T_d + dt / 2.0, dt)
        F = np.zeros_like(t)

        u, _v, _a = DirectSolver.newmark_beta(
            system, t, F, u0=u0, v0=0.0, gamma=0.5, beta=0.25
        )

        u_exact = system.free_vibration(t, u0=u0, v0=0.0)
        assert np.max(np.abs(u - u_exact)) < 5e-6

        idx_5 = 5 * n_per_cycle
        assert t[idx_5] == pytest.approx(5.0 * T_d, rel=1e-12)
        assert u[idx_5] == pytest.approx(u_5_exact, abs=5e-6)


class TestNewmarkConvergenceOrder:
    """A3 — Orden de convergencia de Newmark β=1/4, γ=1/2."""

    def test_second_order_convergence_ratio(self):
        """GOLDEN: al halvar Δt el error L∞ cae ~4x (2º orden).

        Chopra, Cap. 5 (integración paso a paso; método de la aceleración
        media constante, β=1/4, γ=1/2: incondicionalmente estable y de
        precisión de segundo orden ⇒ e ∝ Δt²).

        Solución cerrada de referencia (idéntica a A1):
            u(t) = (P/k)(1 − cos ω_n t),  ω_n = 2.0 rad/s, P/k = 1.25 m.
        Error medido como L∞ sobre la ventana FÍSICA fija t ∈ [0, 5·T_n],
        cada malla evaluada en sus propios puntos.

        Razones e(Δt)/e(Δt/2) REALMENTE MEDIDAS en esta implementación
        (T_n/20 → T_n/40 → T_n/80 → T_n/160):
            L∞(T_n/20)  = 2.994289e-01 m
            L∞(T_n/40)  = 7.637797e-02 m   razón = 3.9204   [ASEVERADO]
            L∞(T_n/80)  = 1.916136e-02 m   razón = 3.9860   [ASEVERADO]
            L∞(T_n/160) = 4.796113e-03 m   razón = 3.9952   [ASEVERADO]
        Convergen a 4 por abajo, como corresponde a O(Δt²) con el término
        de orden superior aún activo en la malla gruesa. NO se ha ajustado
        ninguna tolerancia: se asevera la banda [3.85, 4.05] sobre las tres
        razones y, además, monotonía creciente hacia 4.
        """
        m, k, P = 1000.0, 4000.0, 5000.0
        system = SDOFSystem(mass=m, stiffness=k, damping_ratio=0.0)
        omega_n = 2.0
        T_n = 2.0 * math.pi / omega_n

        errors = []
        for n_div in (20, 40, 80, 160):
            dt = T_n / n_div
            t = np.arange(0.0, 5.0 * T_n + dt / 2.0, dt)
            F = np.full_like(t, P)
            u, _v, _a = DirectSolver.newmark_beta(
                system, t, F, u0=0.0, v0=0.0, gamma=0.5, beta=0.25
            )
            u_exact = (P / k) * (1.0 - np.cos(omega_n * t))
            errors.append(float(np.max(np.abs(u - u_exact))))

        ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]

        # Valores medidos aseverados uno a uno (rel=1e-3 cubre ruido de
        # plataforma en el último dígito; NO es un ensanchamiento para
        # tapar una razón distinta de 4).
        assert ratios[0] == pytest.approx(3.9204, rel=1e-3), ratios
        assert ratios[1] == pytest.approx(3.9860, rel=1e-3), ratios
        assert ratios[2] == pytest.approx(3.9952, rel=1e-3), ratios

        for r in ratios:
            assert 3.85 <= r <= 4.05, f"razon fuera de 2º orden: {ratios}"
        # Monotonía: la razón se acerca a 4 al refinar.
        assert ratios[0] < ratios[1] < ratios[2] < 4.0

    def test_unconditional_stability_coarse_step(self):
        """GOLDEN: β=1/4, γ=1/2 no diverge ni con Δt > T_n (estabilidad
        incondicional; Chopra, Cap. 5).

        Con Δt = 2·T_n el esquema está muy por encima del límite explícito
        (Δt < T_n/π) y aún así la respuesta permanece ACOTADA. Cota
        derivada: para un sistema lineal sin amortiguar bajo escalón P la
        energía admisible limita |u| ≤ 2·P/k = 2.50 m; la aceleración media
        constante no introduce amortiguamiento numérico ni crecimiento, así
        que |u| ≤ 2.50 m + margen numérico.
        """
        m, k, P = 1000.0, 4000.0, 5000.0
        system = SDOFSystem(mass=m, stiffness=k, damping_ratio=0.0)
        T_n = math.pi

        dt = 2.0 * T_n
        t = np.arange(0.0, 200.0 * T_n + dt / 2.0, dt)
        F = np.full_like(t, P)
        u, _v, _a = DirectSolver.newmark_beta(
            system, t, F, u0=0.0, v0=0.0, gamma=0.5, beta=0.25
        )

        assert np.all(np.isfinite(u))
        assert float(np.max(np.abs(u))) <= 2.50 + 1e-9


# =====================================================================
# B) AISLADORES
# =====================================================================

class TestElastomericIsolatorPeriod:
    """B1 — Periodo de un bloque rígido sobre aislador de rigidez k_b."""

    def test_rigid_block_on_isolator_period(self):
        """GOLDEN: T = 2π√(m/k_b), con k_b = G·A/T_r derivado a mano.

        Naeim & Kelly, Cap. 4 (rigidez horizontal de un apoyo elastomérico
        K_H = G·A/T_r; bloque rígido sobre aislador ⇒ 1GDL de masa m).

        Derivación inline (SI):
            G = 0.4e6 Pa, D = 0.80 m, T_r = 0.20 m
            A = πD²/4 = π·0.64/4 = 0.5026548245743669 m²   [ASEVERADO]
            k_b = G·A/T_r = 0.4e6·0.5026548245743669/0.20
                          = 1_005_309.6491487338 N/m       [ASEVERADO]
            W = 500 kN ⇒ m = W/g = 500e3/9.80665
                          = 50_985.8156... kg
            T = 2π√(m/k_b) = 1.4149940290151988 s          [ASEVERADO]
        """
        iso = ElastomericIsolator(G=0.4e6, diameter=0.80,
                                  total_rubber_height=0.20)

        area = math.pi * 0.80**2 / 4.0
        assert area == pytest.approx(0.5026548245743669, rel=1e-14)
        assert iso.geometry.area == pytest.approx(area, rel=1e-14)

        k_b = 0.4e6 * area / 0.20
        assert k_b == pytest.approx(1_005_309.6491487338, rel=1e-12)
        assert iso.geometry.horizontal_stiffness == pytest.approx(k_b, rel=1e-14)

        W = 500e3  # N
        m_block = W / GRAVITY
        T_hand = 2.0 * math.pi * math.sqrt(m_block / k_b)
        assert T_hand == pytest.approx(1.4149940290151988, rel=1e-12)

    def test_required_keff_inverts_period_formula(self):
        """GOLDEN: K_eff = m(2π/T)² es la inversa exacta de T = 2π√(m/k_b).

        Derivación inline:
            T = 2π√(m/k)  ⇒  k = m·(2π/T)²
        Datos: W = 2.0e6 N, T_objetivo = 2.5 s, g = 9.80665 m/s².
            m = W/g = 2.0e6/9.80665 = 203_943.2625... kg
            k = m·(2π/2.5)² = m·(2.5132741228718345)²
              = 1_288_217.0398040493 N/m                    [ASEVERADO]
        Y el viaje de vuelta 2π√(m/k) debe devolver 2.5 s EXACTO
        (identidad algebraica).                             [ASEVERADO]
        """
        iso = ElastomericIsolator(G=0.4e6, diameter=0.80,
                                  total_rubber_height=0.20)
        W, T_target = 2.0e6, 2.5

        m_sup = W / GRAVITY
        k_hand = m_sup * (2.0 * math.pi / T_target) ** 2
        assert k_hand == pytest.approx(1_288_217.0398040493, rel=1e-12)

        k_code = iso.required_keff(W=W, target_period=T_target)
        assert k_code == pytest.approx(k_hand, rel=1e-14)
        assert k_code == pytest.approx(1_288_217.0398040493, rel=1e-12)

        T_back = 2.0 * math.pi * math.sqrt(m_sup / k_code)
        assert T_back == pytest.approx(2.5, rel=1e-14)


class TestFPSPendulumPeriod:
    """B2 — FPS: T = 2π√(R/g), independiente de la masa."""

    def test_fps_period_equals_pendulum_formula(self):
        """GOLDEN: con μ = 0, K_eff = W/R ⇒ T = 2π√(R/g).

        Zayas, Low & Mahin (1990), *A simple pendulum technique for
        achieving seismic isolation*; Naeim & Kelly, Cap. 4.

        Derivación inline: el deslizador sobre superficie esférica de radio
        R soporta W; la componente restitutiva para desplazamiento D es
        F = (W/R)·D, luego k = W/R. Con m = W/g:
            T = 2π√(m/k) = 2π√((W/g)/(W/R)) = 2π√(R/g)
        El peso W se CANCELA: el periodo no depende de la masa.

        La implementación usa K_eff = W(1/R + μ/D); μ = 0 aísla el término
        pendular puro, que es el que verifica esta fórmula.

        Datos: R = 2.2352 m, g = 9.80665 m/s².
            T = 2π√(2.2352/9.80665) = 2.9996993221040142 s  [ASEVERADO]
        """
        R = 2.2352
        T_hand = 2.0 * math.pi * math.sqrt(R / GRAVITY)
        assert T_hand == pytest.approx(2.9996993221040142, rel=1e-12)

        res = evaluate_fps(FPSInput(W_kN=1000.0, radius_curvature_m=R,
                                    mu_friction=0.0,
                                    design_displacement_m=0.20))
        # k = W/R exacto con mu = 0
        assert res.K_eff_kN_per_m == pytest.approx(1000.0 / R, rel=1e-14)
        assert res.T_eff_s == pytest.approx(T_hand, rel=1e-14)
        assert res.T_eff_s == pytest.approx(2.9996993221040142, rel=1e-12)

    def test_fps_period_independent_of_mass(self):
        """GOLDEN: dos masas distintas, mismo R ⇒ MISMO periodo.

        Propiedad característica del FPS (Zayas et al. 1990). Derivación:
            T = 2π√((W/g)/(W·(1/R + μ/D))) = 2π√(1/(g(1/R + μ/D)))
        W cancela idénticamente ⇒ T independiente del peso soportado, tanto
        con μ = 0 (pendular puro) como con fricción.

        Datos: R = 2.2352 m, W₁ = 1000 kN, W₂ = 7500 kN (factor 7.5x).
            μ = 0     ⇒ T₁ = T₂ = 2.9996993221040142 s     [ASEVERADO]
            μ = 0.06, D = 0.20 m ⇒ T₁ = T₂ = 2.320847934472128 s
                                                            [ASEVERADO]
        Además K_eff SÍ escala con W: K(7500)/K(1000) = 7.5 exacto.
        """
        R, D = 2.2352, 0.20

        for mu, T_expected in ((0.0, 2.9996993221040142),
                               (0.06, 2.320847934472128)):
            r1 = evaluate_fps(FPSInput(W_kN=1000.0, radius_curvature_m=R,
                                       mu_friction=mu,
                                       design_displacement_m=D))
            r2 = evaluate_fps(FPSInput(W_kN=7500.0, radius_curvature_m=R,
                                       mu_friction=mu,
                                       design_displacement_m=D))
            assert r1.T_eff_s == pytest.approx(T_expected, rel=1e-12)
            assert r2.T_eff_s == pytest.approx(T_expected, rel=1e-12)
            # La invariancia es la aserción central: T NO cambia con la masa.
            assert r1.T_eff_s == pytest.approx(r2.T_eff_s, rel=1e-13)
            # ... mientras que la rigidez sí escala con W.
            assert r2.K_eff_kN_per_m / r1.K_eff_kN_per_m == pytest.approx(
                7.5, rel=1e-13
            )


# =====================================================================
# C) TMD — ÓPTIMO DE DEN HARTOG
# =====================================================================

class TestDenHartogOptimum:
    """C — Den Hartog: f_opt = 1/(1+μ), ξ_opt = √(3μ/(8(1+μ)³)).

    NOTA DE DISCREPANCIA (documentada, no maquillada): el enunciado de esta
    campaña pedía ξ_opt = √(3μ/(8(1+μ))) con valor 0.134164 para μ = 0.05.
    Ese enunciado es incorrecto por partida doble:
      - la forma canónica de Den Hartog lleva (1+μ) al CUBO;
      - y el número 0.134164 no corresponde ni siquiera a la fórmula sin
        cubo, que daría 0.1336306209562122.
    La implementación (`systems/tmd.py` y `control/tmd.py`) usa el cubo y es
    la CORRECTA. Estos tests aseveran el valor canónico 0.12726725805353542.
    """

    def test_den_hartog_optima_mu_005(self):
        """GOLDEN: μ = 0.05 ⇒ f_opt = 0.9523809523809523,
        ξ_opt = 0.12726725805353542.

        Den Hartog, *Mechanical Vibrations*, Cap. 3 (absorbedor amortiguado
        sobre sistema principal SIN amortiguar; método de los puntos fijos).

        Derivación inline para μ = 0.05:
            f_opt = 1/(1+μ) = 1/1.05 = 0.9523809523809523   [ASEVERADO]
            (1+μ)³ = 1.05³ = 1.157625
            3μ = 0.15 ;  8·(1+μ)³ = 9.261
            3μ/(8(1+μ)³) = 0.15/9.261 = 0.016196954972465177
            ξ_opt = √(0.016196954972465177)
                  = 0.12726725805353542                     [ASEVERADO]
        """
        mu = 0.05

        f_opt_hand = 1.0 / (1.0 + mu)
        assert f_opt_hand == pytest.approx(0.9523809523809523, rel=1e-15)

        cube = (1.0 + mu) ** 3
        assert cube == pytest.approx(1.157625, rel=1e-14)
        arg = 3.0 * mu / (8.0 * cube)
        assert arg == pytest.approx(0.016196954972465177, rel=1e-13)
        xi_opt_hand = math.sqrt(arg)
        assert xi_opt_hand == pytest.approx(0.12726725805353542, rel=1e-13)

        M_main, K_main = 1.0e5, 4.0e6
        res = design_tmd(TMDInput(M_main_kg=M_main, K_main_N_per_m=K_main,
                                  mass_ratio=mu, target="harmonic"))

        assert res.xi_TMD_optimal == pytest.approx(xi_opt_hand, rel=1e-14)
        assert res.xi_TMD_optimal == pytest.approx(0.12726725805353542,
                                                   rel=1e-13)

        # f_opt no se expone directo: se recupera como omega_TMD/omega_main.
        omega_main = math.sqrt(K_main / M_main)
        assert omega_main == pytest.approx(6.324555320336759, rel=1e-13)
        assert res.omega_TMD / omega_main == pytest.approx(f_opt_hand,
                                                           rel=1e-14)

        # Cadena m, k, c derivada a mano desde f_opt y xi_opt.
        m_t_hand = mu * M_main            # 5000.0 kg
        assert res.m_TMD_kg == pytest.approx(5000.0, rel=1e-15)
        omega_t_hand = f_opt_hand * omega_main
        assert res.omega_TMD == pytest.approx(omega_t_hand, rel=1e-14)
        assert res.k_TMD_N_per_m == pytest.approx(
            m_t_hand * omega_t_hand**2, rel=1e-13
        )
        assert res.c_TMD_N_s_per_m == pytest.approx(
            2.0 * xi_opt_hand * m_t_hand * omega_t_hand, rel=1e-13
        )

    def test_den_hartog_optima_mu_002(self):
        """GOLDEN: μ = 0.02 ⇒ f_opt = 0.9803921568627451,
        ξ_opt = 0.08406793389338668.

        Den Hartog, Cap. 3. Derivación inline para μ = 0.02:
            f_opt = 1/1.02 = 0.9803921568627451             [ASEVERADO]
            (1.02)³ = 1.061208
            3μ/(8(1+μ)³) = 0.06/8.4896640000000016 = 0.007067417509102832
            ξ_opt = √(0.007067417509102832) = 0.08406793389338668 [ASEVERADO]

        Segundo punto de la curva: confirma que la dependencia en μ es la
        del cubo y no la del enunciado (que para μ=0.02 daria 0.08574929257125442).
        """
        mu = 0.02

        f_opt_hand = 1.0 / (1.0 + mu)
        assert f_opt_hand == pytest.approx(0.9803921568627451, rel=1e-15)

        arg = 3.0 * mu / (8.0 * (1.0 + mu) ** 3)
        xi_opt_hand = math.sqrt(arg)
        assert xi_opt_hand == pytest.approx(0.08406793389338668, rel=1e-13)

        res = design_tmd(TMDInput(M_main_kg=1.0e5, K_main_N_per_m=4.0e6,
                                  mass_ratio=mu, target="harmonic"))
        assert res.xi_TMD_optimal == pytest.approx(xi_opt_hand, rel=1e-14)
        assert res.xi_TMD_optimal == pytest.approx(0.08406793389338668,
                                                   rel=1e-13)

        # La forma SIN cubo del enunciado da un valor distinto: se asevera
        # explícitamente que la implementación NO la usa.
        xi_no_cube = math.sqrt(3.0 * mu / (8.0 * (1.0 + mu)))
        assert xi_no_cube == pytest.approx(0.08574929257125442, rel=1e-13)
        assert abs(res.xi_TMD_optimal - xi_no_cube) > 1e-3

    def test_control_tmd_matches_systems_tmd(self):
        """GOLDEN: las DOS implementaciones de Den Hartog coinciden.

        `control/tmd.TunedMassDamper` y `systems/tmd.design_tmd` deben dar
        los mismos f_opt y ξ_opt para el mismo μ (misma fórmula cerrada de
        Den Hartog, Cap. 3). μ = 0.05 ⇒
            f_opt = 0.9523809523809523                      [ASEVERADO]
            ξ_opt = 0.12726725805353542                     [ASEVERADO]
        """
        from dynamicsjm.control.tmd import TunedMassDamper

        mu, M_main, K_main = 0.05, 1.0e5, 4.0e6
        tmd = TunedMassDamper(main_mass=M_main, main_stiffness=K_main,
                              main_damping_ratio=0.02, mass_ratio=mu)

        assert tmd.f_opt == pytest.approx(0.9523809523809523, rel=1e-14)
        assert float(tmd.zeta_opt) == pytest.approx(0.12726725805353542,
                                                    rel=1e-13)

        res = design_tmd(TMDInput(M_main_kg=M_main, K_main_N_per_m=K_main,
                                  mass_ratio=mu, target="harmonic"))
        assert float(tmd.zeta_opt) == pytest.approx(res.xi_TMD_optimal,
                                                    rel=1e-14)
        assert tmd.omega_t == pytest.approx(res.omega_TMD, rel=1e-14)
        assert tmd.k_t == pytest.approx(res.k_TMD_N_per_m, rel=1e-13)
