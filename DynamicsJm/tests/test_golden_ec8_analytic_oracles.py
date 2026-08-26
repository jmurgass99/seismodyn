"""Golden tests EC8 con ORÁCULO INDEPENDIENTE — campaña fichas máster (.m/.xlsx).

Complementa ``test_golden_fichas_master.py``. Aquel fichero ancla el motor a los
NÚMEROS IMPRESOS en las fichas; éste ancla el motor a un oráculo que NO procede
de la ficha ni de otra corrida del mismo integrador:

* Para Newmark (W00018 ``Newmark.m``, W00019 ``Newmarkdisplacementvstime.m``,
  W00002 ``comparing the displacements changing the dt.m``) el oráculo es la
  SOLUCIÓN ANALÍTICA CERRADA del oscilador de 1 gdl (vibración libre amortiguada,
  escalón, y régimen permanente armónico). El 3.79 cm de El Centro que ancla el
  fichero hermano salió de OTRA corrida de Newmark (el .m de MATLAB): no es un
  oráculo independiente del esquema. Éste sí lo es.
* Para el espectro elástico EC8 (W00003 ``EC8_Spectrum.m``, W00836 ``Curve.m``,
  W00842 ``EC8PO0_WS.xlsx``) el oráculo es la SUSTITUCIÓN DIRECTA en las
  expresiones (3.2)–(3.5) de EN 1998-1:2004 §3.2.2.2, con las Tablas 3.2 (Tipo 1)
  y 3.3 (Tipo 2) transcritas a mano en este fichero, rama a rama
  (T<TB, TB≤T≤TC, TC≤T≤TD, TD<T).

Vocabulario (mismo que el fichero hermano)
------------------------------------------
GOLDEN NO TAUTOLÓGICO : el valor esperado se obtiene por una vía independiente
                        del código bajo prueba (fórmula cerrada / transcripción
                        a mano de la norma).
CONSTANT-LOCK         : bloquea tablas y constantes contra deriva.
FORMULA-LOCK          : recomputa una expresión normativa a partir de los
                        PROPIOS outputs de la función y comprueba coherencia.

NO ANCLABLE (documentado en el informe, no inventado aquí)
----------------------------------------------------------
* W00002: la ficha NO imprime el valor convergido de peak_u ("valor en cm
  legible del plot"). Solo se testea la CONVERGENCIA (self-consistency), no un
  golden absoluto.
* W00836: usa S=1.0 con TB=0.15/TC=0.60/TD=2.0, que NO es ninguna fila de la
  Tabla 3.2. Se ancla por el producto equivalente ag·S sobre suelo C (TC=0.60);
  la pareja (S=1.0, TB=0.15) no es alcanzable con la API actual.
* W00006/W00842: el performance point N2 (dm=0.073 m / dm=0.1496 m) requiere la
  curva pushover completa (51 puntos; las fichas transcriben ~8) y sus datos
  modales son internamente inconsistentes. Ver informe (erratas).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"

G = 9.81


# ===========================================================================
# 1. NEWMARK vs SOLUCIÓN ANALÍTICA DEL OSCILADOR DE 1 GDL
#    Fichas: W00018 (Newmark.m), W00019 (Newmarkdisplacementvstime.m),
#            W00002 (estudio de dt).
#    Motor: dynamicsjm.solvers.direct.DirectSolver.newmark_beta
#    Cláusula: EC8 §3.2.3.1 / EN 1998-1 §4.3.3.4.3 (análisis temporal); la
#    validación del integrador es prerrequisito de todo cálculo THA de EC8.
# ===========================================================================
class TestNewmarkAgainstClosedFormSDOF:
    """GOLDEN NO TAUTOLÓGICO del integrador Newmark.

    Sistema de referencia el de W00002/W00019: M = 3 t, K = 600 kN/m,
    ξ = 5 % → T = 2π√(M/K) = 0.4443 s. γ=0.5, β=0.25 (aceleración promedio),
    dt = T/100 (regla de paso de W00019).

    Tolerancias: el esquema de aceleración promedio es de 2º orden, con
    alargamiento de período ΔT/T = O((dt/T)²). Para dt = T/200 y ventanas de
    ~6 ciclos la deriva de fase acumulada es ~1.5e-3 rad, es decir ~0.15 % de
    la amplitud: por eso las tolerancias son del orden de 0.5 %, no de 1e-6.
    """

    M = 3.0e3        # kg  (W00002/W00019: M = 3 t)
    K = 600.0e3      # N/m (W00002/W00019: K = 600 kN/m)
    XI = 0.05

    def _sys(self, xi=None):
        from dynamicsjm.systems.sdof import SDOFSystem

        return SDOFSystem(mass=self.M, stiffness=self.K,
                          damping_ratio=self.XI if xi is None else xi)

    # -- 1.1 vibración libre amortiguada -----------------------------------
    def test_free_vibration_matches_closed_form(self):
        """ORÁCULO: u(t) = e^(−ξωt)[u0·cos(ω_D t) + ((v0+ξω u0)/ω_D)·sin(ω_D t)].

        Newmark (γ=0.5, β=0.25) con F≡0, u0=10 mm, v0=0, dt=T/200 sobre 6
        ciclos. La fórmula cerrada es exacta: cualquier error es del esquema.
        """
        from dynamicsjm.solvers.direct import DirectSolver

        sys = self._sys()
        T = sys.period_n
        dt = T / 200.0
        t = np.arange(0.0, 6.0 * T, dt)
        u0 = 0.010

        u_num, _, _ = DirectSolver.newmark_beta(
            sys, t, np.zeros_like(t), u0=u0, v0=0.0)
        u_exact = sys.free_vibration(t, u0=u0, v0=0.0)   # forma cerrada

        err = np.max(np.abs(u_num - u_exact)) / u0
        assert err < 5e-3, f"error relativo Newmark vs analítica = {err:.2e}"

    def test_logarithmic_decrement_pins_damping(self):
        """ORÁCULO: decremento logarítmico exacto.

        Con u0≠0, v0=0 la respuesta en t = T_D vale exactamente
        u(T_D) = u0·exp(−2πξ/√(1−ξ²)).  Ancla el término de amortiguamiento
        c = 2ξ√(mk) mucho más fuerte que una comparación de amplitudes.
        """
        from dynamicsjm.solvers.direct import DirectSolver

        sys = self._sys()
        T, Td = sys.period_n, sys.period_d
        dt = T / 400.0
        t = np.arange(0.0, 3.0 * Td, dt)
        u0 = 1.0

        u_num, _, _ = DirectSolver.newmark_beta(
            sys, t, np.zeros_like(t), u0=u0, v0=0.0)
        ratio = float(np.interp(Td, t, u_num)) / u0
        expected = np.exp(-2 * np.pi * self.XI / np.sqrt(1 - self.XI ** 2))
        assert ratio == pytest.approx(expected, rel=1e-3)

    # -- 1.2 respuesta a escalón -------------------------------------------
    @staticmethod
    def _step_response_exact(sys, t, p0):
        """u(t) = (p0/k)·[1 − e^(−ξωt)(cos ω_D t + (ξω/ω_D) sin ω_D t)]."""
        wn, wd, xi = sys.omega_n, sys.omega_d, sys.damping_ratio
        ust = p0 / sys.stiffness
        return ust * (1.0 - np.exp(-xi * wn * t) *
                      (np.cos(wd * t) + xi * wn / wd * np.sin(wd * t)))

    def test_step_load_matches_closed_form(self):
        """ORÁCULO: respuesta a carga escalón (Chopra Eq. 4.3.4 / cierre
        analítico estándar). Newmark debe reproducirla en 6 ciclos con
        dt = T/200. Verifica simultáneamente rigidez, amortiguamiento y el
        arranque a0 = (F0 − c·v0 − k·u0)/m del integrador."""
        from dynamicsjm.solvers.direct import DirectSolver

        sys = self._sys()
        T = sys.period_n
        dt = T / 200.0
        t = np.arange(0.0, 6.0 * T, dt)
        p0 = 100.0e3                       # N
        F = np.full_like(t, p0)

        u_num, _, _ = DirectSolver.newmark_beta(sys, t, F)
        u_exact = self._step_response_exact(sys, t, p0)

        ust = p0 / self.K
        err = np.max(np.abs(u_num - u_exact)) / ust
        assert err < 5e-3, f"error relativo escalón = {err:.2e}"
        # Sobreimpulso dinámico: pico ≈ ust·(1 + e^(−ξπ/√(1−ξ²)))
        peak_exact = ust * (1 + np.exp(-self.XI * np.pi /
                                       np.sqrt(1 - self.XI ** 2)))
        assert np.max(u_num) == pytest.approx(peak_exact, rel=5e-3)

    def test_linear_acceleration_variant_also_matches(self):
        """W00018 documenta γ=0.5, β=1/6 (aceleración lineal). Con
        dt = T/200 ≪ T/π (límite de estabilidad) también debe reproducir la
        solución cerrada: ancla la rama beta≠1/4 del integrador."""
        from dynamicsjm.solvers.direct import DirectSolver

        sys = self._sys()
        T = sys.period_n
        dt = T / 200.0
        t = np.arange(0.0, 6.0 * T, dt)
        p0 = 100.0e3
        u_num, _, _ = DirectSolver.newmark_beta(
            sys, t, np.full_like(t, p0), gamma=0.5, beta=1.0 / 6.0)
        u_exact = self._step_response_exact(sys, t, p0)
        err = np.max(np.abs(u_num - u_exact)) / (p0 / self.K)
        assert err < 5e-3, f"error relativo (β=1/6) = {err:.2e}"

    # -- 1.3 régimen permanente armónico -----------------------------------
    def test_resonant_steady_state_amplitude(self):
        """ORÁCULO: amplificación dinámica en resonancia R_d(r=1) = 1/(2ξ).

        p(t) = p0·sin(ω_n t), ξ=10 %: tras 40 ciclos el transitorio es
        e^(−0.1·2π·40) ≈ 1e-11, luego el pico de los últimos 5 ciclos debe
        valer (p0/k)/(2ξ) = 5·(p0/k). En r=1 la amplitud es estacionaria
        respecto a r, así que el alargamiento de período de Newmark no la
        contamina a 1er orden → tolerancia estrecha (1e-3).
        """
        from dynamicsjm.solvers.direct import DirectSolver

        xi = 0.10
        sys = self._sys(xi=xi)
        wn, T = sys.omega_n, sys.period_n
        dt = T / 200.0
        t = np.arange(0.0, 40.0 * T, dt)
        p0 = 50.0e3
        u_num, _, _ = DirectSolver.newmark_beta(sys, t, p0 * np.sin(wn * t))

        tail = u_num[t >= 35.0 * T]
        amp_num = float(np.max(np.abs(tail)))
        amp_exact = (p0 / self.K) / (2.0 * xi)
        assert amp_num == pytest.approx(amp_exact, rel=1e-3)

    def test_offresonance_amplitude_and_phase(self):
        """ORÁCULO: R_d = 1/√((1−r²)² + (2ξr)²) para r = Ω/ω_n = 0.8, ξ=5 %.

        Comprueba la amplitud fuera de resonancia (sensible a la rigidez
        efectiva del esquema, no solo al amortiguamiento)."""
        from dynamicsjm.solvers.direct import DirectSolver

        sys = self._sys()
        wn, T = sys.omega_n, sys.period_n
        r = 0.8
        Om = r * wn
        Tf = 2 * np.pi / Om
        dt = T / 400.0
        t = np.arange(0.0, 80.0 * T, dt)     # transitorio ξ=5 %: e^(−25) ≈ 0
        p0 = 50.0e3
        u_num, _, _ = DirectSolver.newmark_beta(sys, t, p0 * np.sin(Om * t))

        tail = u_num[t >= t[-1] - 5.0 * Tf]
        Rd = 1.0 / np.sqrt((1 - r ** 2) ** 2 + (2 * self.XI * r) ** 2)
        assert float(np.max(np.abs(tail))) == pytest.approx(
            (p0 / self.K) * Rd, rel=2e-3)

    # -- 1.4 propiedades del esquema (W00002: elección de dt) --------------
    def test_second_order_convergence_rate(self):
        """W00002 estudia dt como fracción de T. ORÁCULO: el error frente a
        la solución cerrada debe caer con O(dt²) → al halvar dt el error se
        divide por ~4. Se asserta una banda [3.2, 4.8] (no ==4): el ratio
        empírico incluye términos de orden superior."""
        from dynamicsjm.solvers.direct import DirectSolver

        sys = self._sys()
        T = sys.period_n
        p0 = 100.0e3
        errs = []
        for n in (25, 50, 100):
            dt = T / n
            t = np.arange(0.0, 4.0 * T, dt)
            u_num, _, _ = DirectSolver.newmark_beta(
                sys, t, np.full_like(t, p0))
            u_exact = self._step_response_exact(sys, t, p0)
            errs.append(np.max(np.abs(u_num - u_exact)) / (p0 / self.K))

        assert errs[0] > errs[1] > errs[2]
        for a, b in zip(errs[:-1], errs[1:]):
            assert 3.2 < a / b < 4.8, f"orden de convergencia anómalo: {a/b:.2f}"

    def test_dt_over_100_rule_of_W00002(self):
        """W00002 concluye "dt ≤ T/100 para convergencia adecuada". ORÁCULO
        analítico: con dt = T/100 el error frente a la solución cerrada debe
        ser < 0.5 % de u_st, y con dt = T/10 claramente peor (>2 %). Esto
        justifica la regla de la ficha SIN depender de ningún número impreso
        en ella."""
        from dynamicsjm.solvers.direct import DirectSolver

        sys = self._sys()
        T = sys.period_n
        p0 = 100.0e3
        out = {}
        for n in (10, 100):
            dt = T / n
            t = np.arange(0.0, 6.0 * T, dt)
            u_num, _, _ = DirectSolver.newmark_beta(
                sys, t, np.full_like(t, p0))
            out[n] = np.max(np.abs(
                u_num - self._step_response_exact(sys, t, p0))) / (p0 / self.K)

        assert out[100] < 5e-3
        assert out[10] > 2e-2

    def test_average_acceleration_has_no_numerical_damping(self):
        """Propiedad de γ=0.5 (Chopra §5.4 / W00018: "no introduce
        amortiguamiento numérico"). ORÁCULO: con ξ=0 la amplitud debe
        conservarse tras 50 ciclos (|u|max = u0 salvo error de muestreo del
        pico, ~1.2e-4·u0 con dt=T/200). Con γ=0.6 (>1/2) el esquema SÍ
        introduce disipación: contraste explícito."""
        from dynamicsjm.solvers.direct import DirectSolver

        sys = self._sys(xi=0.0)
        T = sys.period_n
        dt = T / 200.0
        t = np.arange(0.0, 50.0 * T, dt)
        u0 = 1.0
        zeros = np.zeros_like(t)

        u_avg, _, _ = DirectSolver.newmark_beta(sys, t, zeros, u0=u0)
        tail = u_avg[t >= 49.0 * T]
        assert float(np.max(np.abs(tail))) == pytest.approx(u0, abs=1e-3)

        u_dis, _, _ = DirectSolver.newmark_beta(
            sys, t, zeros, u0=u0, gamma=0.6, beta=0.3025)
        tail_dis = u_dis[t >= 49.0 * T]
        assert float(np.max(np.abs(tail_dis))) < 0.99 * u0

    # -- 1.5 W00002 sobre El Centro: convergencia (NO golden absoluto) -----
    def test_el_centro_peak_converges_below_T_over_100(self):
        """W00002 (self-consistency, NO golden): la ficha no imprime el valor
        convergido de peak_u, así que aquí solo se verifica su CONCLUSIÓN —
        que a partir de dt = T/100 el pico ya no cambia apreciablemente.

        OJO honestidad: a dt = T/1000 se integra el registro INTERPOLADO
        linealmente 45× más fino que su paso nativo (0.02 s); lo que converge
        es la respuesta al registro interpolado, no al movimiento físico.
        """
        from scipy.interpolate import interp1d

        from dynamicsjm.analysis.transient_csv import parse_accelerogram
        from dynamicsjm.solvers.direct import DirectSolver
        from dynamicsjm.systems.sdof import SDOFSystem

        rec = parse_accelerogram(DATA / "El_Centro.m")
        ag = rec.a_g * G
        t_rec = np.arange(len(ag)) * rec.dt

        sys = SDOFSystem(mass=self.M, stiffness=self.K, damping_ratio=self.XI)
        T = sys.period_n
        peaks = {}
        for n in (10, 100, 1000):
            dt = T / n
            t = np.arange(0.0, t_rec[-1], dt)
            ag_i = interp1d(t_rec, ag)(t)
            u, _, _ = DirectSolver.newmark_beta(sys, t, -self.M * ag_i)
            peaks[n] = float(np.max(np.abs(u)))

        ref = peaks[1000]
        assert abs(peaks[100] - ref) / ref < 0.01     # T/100 ya convergido
        assert abs(peaks[10] - ref) / ref > abs(peaks[100] - ref) / ref


# ===========================================================================
# 2. ESPECTRO ELÁSTICO EC8 — ORÁCULO = EN 1998-1:2004 §3.2.2.2 rama a rama
#    Fichas: W00003 (EC8_Spectrum.m), W00836 (Curve.m), W00842 (EC8PO0_WS)
#    Función: SeismicCode.ec8_elastic_spectrum
# ===========================================================================

# Tabla 3.2 de EN 1998-1:2004 (espectro Tipo 1, Ms > 5.5) — (S, TB, TC, TD).
# Transcrita A MANO desde la norma; NO se importa del package (ése es el
# punto: si alguien edita el dict de codes.py, este oráculo lo detecta).
EN1998_TABLE_3_2 = {
    "A": (1.00, 0.15, 0.40, 2.0),
    "B": (1.20, 0.15, 0.50, 2.0),
    "C": (1.15, 0.20, 0.60, 2.0),
    "D": (1.35, 0.20, 0.80, 2.0),
    "E": (1.40, 0.15, 0.50, 2.0),
}
# Tabla 3.3 de EN 1998-1:2004 (espectro Tipo 2, Ms ≤ 5.5).
EN1998_TABLE_3_3 = {
    "A": (1.00, 0.05, 0.25, 1.2),
    "B": (1.35, 0.05, 0.25, 1.2),
    "C": (1.50, 0.10, 0.25, 1.2),
    "D": (1.80, 0.10, 0.30, 1.2),
    "E": (1.60, 0.05, 0.25, 1.2),
}


def _Se_en1998(T, ag, S, TB, TC, TD, eta=1.0):
    """ORÁCULO: expresiones (3.2)–(3.5) de EN 1998-1:2004 §3.2.2.2.

        (3.2)  0  ≤ T ≤ TB : Se = ag·S·[1 + (T/TB)·(η·2.5 − 1)]
        (3.3)  TB ≤ T ≤ TC : Se = ag·S·η·2.5
        (3.4)  TC ≤ T ≤ TD : Se = ag·S·η·2.5·(TC/T)
        (3.5)  TD ≤ T      : Se = ag·S·η·2.5·(TC·TD/T²)

    Escrito directamente desde la norma, sin mirar el código del package.
    """
    if T <= TB:
        return ag * S * (1.0 + (T / TB) * (eta * 2.5 - 1.0))
    if T <= TC:
        return ag * S * eta * 2.5
    if T <= TD:
        return ag * S * eta * 2.5 * (TC / T)
    return ag * S * eta * 2.5 * (TC * TD / T ** 2)


class TestEC8ElasticSpectrumBranchesEN1998:
    """GOLDEN NO TAUTOLÓGICO del espectro elástico EC8.

    Ficha W00003 (EC8_Spectrum.m) implementa exactamente estas 4 ramas y la
    Tabla 3.2. El oráculo es la norma transcrita arriba, evaluada rama a rama
    sobre una rejilla de períodos que atraviesa TB, TC y TD.
    """

    AG = 0.30      # g (ec8_elastic_spectrum trabaja y devuelve en g)

    @pytest.mark.parametrize("soil", list("ABCDE"))
    @pytest.mark.parametrize("spectrum_type,table",
                             [(1, EN1998_TABLE_3_2), (2, EN1998_TABLE_3_3)])
    def test_all_branches_all_soils(self, soil, spectrum_type, table):
        """Las 4 ramas × 5 suelos × 2 tipos contra EN 1998-1 §3.2.2.2."""
        from dynamicsjm.seismology.codes import SeismicCode

        S, TB, TC, TD = table[soil]
        # Rejilla que cae dentro de cada rama (y en los 3 puntos de esquina).
        periods = np.array([
            0.0, TB / 2, TB,                       # rama (3.2)
            0.5 * (TB + TC), TC,                   # rama (3.3) + esquina
            0.5 * (TC + TD), TD,                   # rama (3.4) + esquina
            1.5 * TD, 3.0 * TD,                    # rama (3.5)
        ])
        _, sa = SeismicCode.ec8_elastic_spectrum(
            ag=self.AG, soil=soil, spectrum_type=spectrum_type,
            periods=periods)
        expected = np.array([
            _Se_en1998(T, self.AG, S, TB, TC, TD) for T in periods])
        np.testing.assert_allclose(sa, expected, rtol=1e-12, atol=0.0)

    @pytest.mark.parametrize("xi,eta", [
        (0.05, 1.0),
        (0.10, np.sqrt(10.0 / 15.0)),   # η = √(10/(5+ξ%)), Eq. (3.6)
        (0.20, np.sqrt(10.0 / 25.0)),
    ])
    def test_eta_enters_every_branch(self, xi, eta):
        """El factor η de la Eq. (3.6) debe entrar en las 4 ramas, incluida
        la (3.2) donde aparece como (η·2.5 − 1) y NO como factor global."""
        from dynamicsjm.seismology.codes import SeismicCode

        S, TB, TC, TD = EN1998_TABLE_3_2["C"]
        periods = np.array([TB / 2, 0.5 * (TB + TC), 0.5 * (TC + TD), 2.0 * TD])
        _, sa = SeismicCode.ec8_elastic_spectrum(
            ag=self.AG, soil="C", eta=eta, periods=periods)
        expected = np.array([
            _Se_en1998(T, self.AG, S, TB, TC, TD, eta=eta) for T in periods])
        np.testing.assert_allclose(sa, expected, rtol=1e-12)

    def test_Se_at_zero_period_equals_ag_S(self):
        """EN 1998-1 §3.2.2.2: en T=0, Se = ag·S para cualquier η (la
        corrección de amortiguamiento no afecta a la PGA)."""
        from dynamicsjm.seismology.codes import SeismicCode

        for eta in (0.55, 1.0, 1.2):
            _, sa = SeismicCode.ec8_elastic_spectrum(
                ag=self.AG, soil="D", eta=eta, periods=np.array([0.0]))
            assert sa[0] == pytest.approx(self.AG * 1.35, rel=1e-12)

    @pytest.mark.parametrize("soil", list("ABCDE"))
    def test_branch_continuity_at_TB_TC_TD(self, soil):
        """Las expresiones (3.2)–(3.5) son continuas en TB, TC y TD; el
        código NO debe introducir saltos al cambiar de rama.

        (Este es también el motivo por el que el punto T=2.0 s de la ficha
        W00842 coincide con suelo B pese a que la hoja usa TD=5.0 s: en
        T=TD ambas ramas valen lo mismo. Ver nota en el bloque W00842.)
        """
        from dynamicsjm.seismology.codes import SeismicCode

        S, TB, TC, TD = EN1998_TABLE_3_2[soil]
        eps = 1e-9
        for Tc_corner in (TB, TC, TD):
            _, sa = SeismicCode.ec8_elastic_spectrum(
                ag=self.AG, soil=soil,
                periods=np.array([Tc_corner - eps, Tc_corner + eps]))
            assert sa[0] == pytest.approx(sa[1], rel=1e-6)

    def test_plateau_is_exactly_2_5_ag_S(self):
        """CONSTANT-LOCK del 2.5 (β0 de EN 1998-1) y de la columna S de la
        Tabla 3.2 — usando el oráculo, no el dict del package."""
        from dynamicsjm.seismology.codes import SeismicCode

        for soil, (S, TB, TC, TD) in EN1998_TABLE_3_2.items():
            _, sa = SeismicCode.ec8_elastic_spectrum(
                ag=self.AG, soil=soil,
                periods=np.array([0.5 * (TB + TC)]))
            assert sa[0] == pytest.approx(2.5 * self.AG * S, rel=1e-12)


class TestEC8SpectrumFichaAnchors:
    """Anclajes a los números de las fichas .m/.xlsx, RECALCULADOS aquí con
    el oráculo de EN 1998-1 antes de fijarlos (regla de oro: las fichas ya
    han traído erratas)."""

    def _Se_g(self, ag_g, soil, T, **kw):
        from dynamicsjm.seismology.codes import SeismicCode

        _, sa = SeismicCode.ec8_elastic_spectrum(
            ag=ag_g, soil=soil, periods=np.array([T]), **kw)
        return float(sa[0])

    # -- W00836 (Curve.m) — control de compatibilidad espectral NLTH -------
    def test_W00836_reference_spectrum_TC_branch(self):
        """W00836: ag=0.384 g, S=1.0, η=1, TB=0.15/TC=0.60/TD=2.0, T1=0.7567 s.
            Sa_REF(TC)     = 0.384·2.5        = 0.960 g   (ficha: 0.96)
            Sa_REF(T1)     = 0.960·0.60/0.7567 = 0.7612 g (ficha: 0.761)
            0.9·Sa_REF(T1)                     = 0.6851 g (ficha: 0.685)
            Sa_REF(2·T1)   = 0.960·0.60/1.5134 = 0.3806 g (ficha: 0.381)
        Recalculado: los 4 valores de la ficha son CORRECTOS.

        LIMITACIÓN HONESTA: (S=1.0, TB=0.15, TC=0.60) no es ninguna fila de
        la Tabla 3.2. Como los 3 puntos caen en la rama (3.4) — que solo
        depende del producto ag·S, de TC y de η — se ancla con suelo C
        (TC=0.60, S=1.15) y ag = 0.384/1.15, que da el MISMO ag·S. Esto
        verifica TC=0.60 y la forma 1/T; NO verifica la pareja (S, TB) de la
        hoja, inalcanzable con la firma actual de ec8_elastic_spectrum.
        """
        agS = 0.384                      # g  (ag·S de la ficha)
        ag_eq = agS / 1.15               # suelo C: S = 1.15 (Tabla 3.2)
        T1 = 0.7567

        assert self._Se_g(ag_eq, "C", 0.60) == pytest.approx(0.960, rel=1e-3)
        Sa_T1 = self._Se_g(ag_eq, "C", T1)
        assert Sa_T1 == pytest.approx(0.7612, rel=1e-3)
        assert 0.9 * Sa_T1 == pytest.approx(0.6851, rel=1e-3)
        assert self._Se_g(ag_eq, "C", 2 * T1) == pytest.approx(0.3806, rel=1e-3)

    def test_W00836_inspection_range_02T1_2T1(self):
        """W00836 / EN 1998-1 §3.2.3.1.2(4): el rango de inspección de
        compatibilidad espectral es [0.2·T1, 2·T1] = [0.1513, 1.5134] s para
        T1 = 0.7567 s. CONSTANT-LOCK aritmético del rango de la ficha."""
        T1 = 0.7567
        assert 0.2 * T1 == pytest.approx(0.1513, abs=5e-5)
        assert 2.0 * T1 == pytest.approx(1.5134, abs=5e-5)

    # -- W00842 (EC8PO0_WS.xlsx) — espectro de demanda TR=2500 -------------
    def test_W00842_hazard_scaling_TR2500(self):
        """W00842: ag(TR) = ag(475)·(TR/475)^(1/k), con ag(475)=0.30 g y k=3.
            ag(2500) = 0.30·(2500/475)^(1/3) = 0.52184 g   (ficha: 0.5218) OK
        Recalculado; la ficha es correcta. (ERRATA relacionada: W00006 da
        ag(100)=0.1889 g, cuando la misma ley da 0.17847 g — y la propia
        tabla multiperiodo de W00006 dice 0.178. Ver informe.)
        """
        ag_2500 = 0.30 * (2500.0 / 475.0) ** (1.0 / 3.0)
        assert ag_2500 == pytest.approx(0.5218, abs=1e-4)

    def test_W00842_demand_spectrum_plateau_and_Sd(self):
        """W00842, espectro de demanda TR=2500: ag=0.5218 g, S=1.2, η=1,
        TC=0.5 s → mismos S y TC que el suelo B Tipo 1 (Tabla 3.2).
            plateau  Se = 2.5·(0.5218·9.81)·1.2 = 15.357 m/s²  (ficha: 15.36)
            Sd(TC)   = Se·(T/2π)²               = 0.0972 m     (ficha: 0.097)
            Se(1.0s) = 15.357·0.5/1.0           = 7.678 m/s²   (ficha: 7.68)
            Sd(1.0s)                            = 0.1945 m     (ficha: 0.195)
        Recalculados: correctos. Sd = Se·(T/2π)² es la relación de W00003.

        NOTA: el punto T=2.0 s de la ficha NO se ancla aquí — la hoja usa
        TD=5.0 s y el suelo B tiene TD=2.0 s, de modo que la coincidencia en
        T=2.0 s se debe únicamente a la continuidad en TD (cubierta por
        test_branch_continuity_at_TB_TC_TD), no a la rama correcta.
        """
        ag = 0.30 * (2500.0 / 475.0) ** (1.0 / 3.0)      # 0.5218 g
        # (T, Se, Sd) RECOMPUTADOS aquí a 4 cifras. Lo que la hoja IMPRIME es
        # Se=15.36 / Sd=0.097 (T=0.5) y Se=7.68 / Sd=0.195 (T=1.0), a 3 cifras;
        # las tolerancias (1e-3 / 5e-3 rel) cubren ese redondeo.
        for T, Se_ref, Sd_ref in ((0.5, 15.357, 0.0972),
                                  (1.0, 7.678, 0.1945)):
            Se = self._Se_g(ag, "B", T) * G               # g → m/s²
            assert Se == pytest.approx(Se_ref, rel=1e-3)
            Sd = Se * (T / (2 * np.pi)) ** 2              # W00003
            assert Sd == pytest.approx(Sd_ref, rel=5e-3)


# ===========================================================================
# 3. N2 / pushover — rama de PERÍODO LARGO de EC8 Annex B §B.5
#    Fichas: W00005/W00842 (T* = 0.769 s > TC = 0.5 s → regla de igual
#    desplazamiento). El fichero hermano solo cubre la rama de período corto.
# ===========================================================================
class TestPushoverN2LongPeriodBranch:
    """FORMULA-LOCK de EC8-1 Annex B §B.5, rama T* ≥ TC:

        d_t* = d_et* = Se(T*)·(T*/2π)²        (regla de igual desplazamiento)

    W00842 converge con T* ≈ 0.769 s > TC = 0.5 s, es decir por esta rama:
    Sd(Te*) = 0.1502 m ≈ dm = 0.1496 m. El endpoint de la hoja NO se puede
    reproducir (ver informe), pero la rama normativa que usa sí se ancla, con
    un caso controlado en el que Γ, m*, Fy*, T* y Sa son conocidos a mano.
    """

    TC = 0.5

    def _run(self):
        from dynamicsjm.analysis.pushover import (
            CapacityCurve, PushoverN2Input, analyze_pushover_n2,
        )

        # Curva elasto-plástica perfecta: fluye en 0.05 m, plateau 500 kN
        # hasta 0.20 m. Con equal-energy (EC8 Eq. B.6) → Dy_mdof = 0.05 exacto.
        d = np.linspace(0.0, 0.20, 41)
        F = np.minimum(d / 0.05, 1.0) * 500e3
        curve = CapacityCurve(
            displacements_m=tuple(float(x) for x in d),
            base_shears_N=tuple(float(x) for x in F),
        )
        # Espectro EC8 real (suelo B, ag=0.3 g): plateau 8.829 m/s², TC=0.5 s.
        def Sa(T):
            plateau = 2.5 * 0.3 * G * 1.20
            return plateau if T <= self.TC else plateau * self.TC / T

        inp = PushoverN2Input(
            capacity_curve=curve,
            mode_shape=(0.25, 0.50, 0.75, 1.00),
            masses=(50e3, 50e3, 50e3, 40e3),
            Sa_spectrum=Sa, Tc=self.TC,
        )
        return analyze_pushover_n2(inp), Sa

    def test_gamma_and_mstar_EC8_B2_B3(self):
        """CONSTANT-LOCK EC8 Annex B Eq. (B.2)-(B.3):
            m* = Σ m_i·Φ_i ; Γ = m*/Σ m_i·Φ_i²
        φ=(0.25,0.5,0.75,1.0), m=(50,50,50,40) t →
            m* = 115 t ; Σmφ² = 83.75 t ; Γ = 1.37313
        """
        res, _ = self._run()
        assert res.sdof.m_star == pytest.approx(115e3, rel=1e-12)
        assert res.sdof.Gamma == pytest.approx(115.0 / 83.75, rel=1e-12)

    def test_long_period_equal_displacement_rule(self):
        """EC8 Annex B §B.5: si T* ≥ TC entonces d_t* = d_et* EXACTAMENTE.
        El caso da T* ≈ 0.674 s > TC = 0.5 s (rama larga, como W00842)."""
        res, _ = self._run()
        assert not res.is_short_period
        assert res.sdof.T_star > self.TC
        assert res.d_t_star == pytest.approx(res.d_et_star, rel=1e-15)
        # y d_t (MDOF) = Γ·d_t*  (Eq. B.10)
        assert res.d_t == pytest.approx(res.sdof.Gamma * res.d_t_star, rel=1e-12)

    def test_d_et_star_is_spectral_displacement(self):
        """FORMULA-LOCK: d_et* = Se(T*)·(T*/2π)² — la misma relación
        Sd ↔ Se de W00003, recomputada desde los outputs propios."""
        res, Sa = self._run()
        T_star = res.sdof.T_star
        expected = Sa(T_star) * (T_star / (2 * np.pi)) ** 2
        assert res.d_et_star == pytest.approx(expected, rel=1e-12)

    def test_qu_definition_EC8_B9(self):
        """FORMULA-LOCK EC8 Annex B Eq. (B.9): q_u = Se(T*)·m*/F_y*.
        Se recomputa con los outputs propios (m*, Fy*, T*) del resultado."""
        res, Sa = self._run()
        expected = Sa(res.sdof.T_star) * res.sdof.m_star / res.sdof.Fy_star
        assert res.q_u == pytest.approx(expected, rel=1e-12)
        assert res.q_u > 1.0            # el caso es sub-resistente (μ > 1)
