"""Golden tests — campaña "fichas máster .m → packages" (DynamicsJm).

Ancla las funciones canónicas YA EXISTENTES de DynamicsJm a los valores
numéricos de las fichas .m del máster (UPC, PBSD). Cada test cita el WorkID
de la ficha y la cláusula de Eurocódigo correspondiente.

Honestidad del golden (distinción importante)
---------------------------------------------
* GOLDEN NO TAUTOLÓGICO (un único caso real): la respuesta espectral de
  El Centro. El valor 3.79 cm proviene de una integración temporal de Newmark
  INDEPENDIENTE (script MATLAB ``Newmark.m`` / ``Spectraofacceleration.m`` con
  dt adaptativo) — W00018/W00021. Aquí lo reproducimos con el motor ZOH de
  ``ResponseSpectrum.compute_spectra`` (solución exacta entre muestras): dos
  integradores independientes coinciden en un número que ninguno "consulta".
* CONSTANT / CONVENTION LOCKS (regresión): el espectro elástico EC8 (tabla 3.2
  de suelos), ξeq/η del DDBD, He, Me y el perfil modal parabólico. En estos
  casos el número de la ficha ES la fórmula evaluada a mano; el test bloquea la
  deriva de constantes/tablas/convenios (p.ej. que alguien edite el dict de
  suelos EC8 o el coeficiente 0.565 de Priestley), llamando SIEMPRE a la función
  del package — pero NO es una verificación independiente del resultado. (Los
  constant-locks que no llamarían a código del package — p.ej. Sd=Se·(T/2π)²,
  θy=0.5εy·Lb/hb, que no tienen función dedicada — se omiten por tautológicos.)
* FORMULA-LOCK: la corrección de período corto N2 (EC8 Annex B.5) recomputa la
  expresión a partir de los PROPIOS outputs de analyze_pushover_n2 (d_et*, qu,
  T*) y comprueba d_t*; detecta una fórmula B.5 rota en el código fuente.

Las fichas .m viven en ``_EXTRACCION_DOCUMENTOS/fichas/`` (fuera del árbol del
package). El registro El Centro SÍ está embebido en ``tests/data/El_Centro.m``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"


# ---------------------------------------------------------------------------
# 1. GOLDEN NO TAUTOLÓGICO — Newmark + espectro de respuesta de El Centro
#    Fichas: W00018 (Newmark.m), W00021 (Spectraofacceleration.m),
#            W00002 (convergencia dt, define el SDOF M=3t/K=600kN/m → T=0.4443s)
#    Cláusula: EC8 §3.2.2 (espectro de respuesta elástico, base metodológica)
# ---------------------------------------------------------------------------
class TestElCentroNewmarkGolden:
    """El Centro, T=0.444 s, ξ=5%, Newmark β=0.25/γ=0.5 → Sd = 3.79 cm.

    Valor de referencia explícito en W00021 (Task 1.1, línea 62-63 de la ficha)
    y W00018. Es el ÚNICO golden no tautológico: el 3.79 cm sale de la
    integración temporal del .m (MATLAB) y lo reproduce el motor ZOH/Newmark de
    Python sobre el MISMO registro real embebido (tests/data/El_Centro.m).
    """

    SD_FICHA_M = 0.0379       # 3.79 cm (W00021)
    T_TASK = 0.444            # s (W00021); = 2π√(M/K) con M=3t, K=600kN/m (W00002)

    def _load_el_centro_ms2(self):
        from dynamicsjm.analysis.transient_csv import parse_accelerogram

        rec = parse_accelerogram(DATA / "El_Centro.m")
        # a_g está en g; el espectro trabaja en m/s².
        ag_ms2 = rec.a_g * 9.81
        return ag_ms2, rec.dt

    def test_sdof_period_from_W00002_inputs(self):
        """W00002: M=3 t, K=600 kN/m, ξ=5% → T = 2π√(M/K) = 0.4443 s.

        Constant-lock del SDOF que define el caso de El Centro (anclaje del
        período usado por el golden). Usa SDOFSystem (canónico)."""
        from dynamicsjm.systems.sdof import SDOFSystem

        sys = SDOFSystem(mass=3.0e3, stiffness=600.0e3, damping_ratio=0.05)
        assert sys.period_n == pytest.approx(0.4443, abs=1e-3)

    def test_el_centro_Sd_matches_ficha_via_zoh_default(self):
        """GOLDEN: compute_spectra (ZOH, default de producción) reproduce
        Sd(T=0.444 s, ξ=5%) = 3.79 cm de El Centro (W00021/W00018).

        Tolerancia 2% (rel) — el motor ZOH da 3.784 cm, a 0.2% de la ficha.
        NO se usa el path Newmark a dt nativo 0.02 s (3.91 cm, integración
        gruesa): el .m integró con dt adaptativo min(0.01, T/100)."""
        from dynamicsjm.seismology.spectra import ResponseSpectrum

        ag, dt = self._load_el_centro_ms2()
        periods = np.array([self.T_TASK])
        Sd, _, _ = ResponseSpectrum.compute_spectra(ag, dt, periods, damping=0.05)
        assert Sd[0] == pytest.approx(self.SD_FICHA_M, rel=0.02)

    def test_el_centro_Sd_matches_ficha_via_newmark_fine_dt(self):
        """GOLDEN (cierre del integrador Newmark canónico): replicando la
        regla de paso del .m (dt_int = min(0.01, T/100), interpolación lineal
        del acelerograma — W00021 línea 20/88), DirectSolver.newmark_beta da
        Sd ≈ 3.80 cm sobre El Centro. Ancla el integrador en sí (no el ZOH)."""
        from scipy.interpolate import interp1d

        from dynamicsjm.systems.sdof import SDOFSystem
        from dynamicsjm.solvers.direct import DirectSolver

        ag, dt = self._load_el_centro_ms2()
        t = np.arange(len(ag)) * dt
        dt_int = min(0.01, self.T_TASK / 100.0)        # regla del .m (W00021)
        t_fine = np.arange(0.0, t[-1], dt_int)
        ag_fine = interp1d(t, ag)(t_fine)

        wn = 2 * np.pi / self.T_TASK
        sdof = SDOFSystem(mass=1.0, stiffness=wn ** 2, damping_ratio=0.05)
        u, _, _ = DirectSolver.newmark_beta(sdof, t_fine, -ag_fine)
        Sd = float(np.max(np.abs(u)))
        assert Sd == pytest.approx(self.SD_FICHA_M, abs=5e-4)   # ±0.05 cm

    def test_el_centro_pga_matches_ficha(self):
        """W00021: El Centro PGA = 0.349 g. Constant-lock del registro
        embebido (garantiza que el .m no se ha alterado/truncado)."""
        ag_g, _ = self._load_el_centro_ms2()
        pga_g = float(np.max(np.abs(ag_g))) / 9.81
        assert pga_g == pytest.approx(0.349, abs=0.01)


# ---------------------------------------------------------------------------
# 2. CONSTANT-LOCK — Espectro elástico EC8 (EN 1998-1 §3.2.2.2, Tabla 3.2)
#    Ficha: W00003 (EC8_Spectrum.m). Función: SeismicCode.ec8_elastic_spectrum
#    Cláusula: EC8 §3.2.2.2, Expresiones (3.2)–(3.5); Tabla 3.2 (Tipo 1)
# ---------------------------------------------------------------------------
class TestEC8ElasticSpectrumGolden:
    """Espectro elástico EC8 Tipo 1 anclado a los valores de la ficha W00003.

    Constant-lock del diccionario de suelos (Tabla 3.2) y de la fórmula del
    plateau Se(Tc) = ag·S·η·2.5. La ficha calcula a mano:
        Suelo B, ag=0.3g: Se(Tc=0.5s) = 0.3g·1.20·2.5 = 8.829 m/s² (≈0.9g)
        Suelo D, ag=0.3g: Se(Tc=0.8s) = 0.3g·1.35·2.5 = 9.932 m/s² (≈1.01g)

    OJO unidades: ec8_elastic_spectrum devuelve Sa EN g (con ag en g). Para
    comparar con la ficha (m/s²) multiplico por 9.81.
    """

    G = 9.81

    def _Se_at(self, ag_g, soil, T):
        from dynamicsjm.seismology.codes import SeismicCode

        periods = np.array([T])
        _, sa_g = SeismicCode.ec8_elastic_spectrum(ag=ag_g, soil=soil, periods=periods)
        return float(sa_g[0]) * self.G        # g → m/s²

    def test_soil_B_plateau_W00003(self):
        """W00003: Suelo B, ag=0.3g, Tc=0.5s → Se = 8.829 m/s²."""
        Se = self._Se_at(0.3, "B", 0.5)
        assert Se == pytest.approx(8.829, rel=1e-3)

    def test_soil_D_plateau_W00003(self):
        """W00003: Suelo D, ag=0.3g, Tc=0.8s → Se = 9.932 m/s²."""
        Se = self._Se_at(0.3, "D", 0.8)
        assert Se == pytest.approx(9.932, rel=1e-3)

    def test_soil_table_3_2_corner_periods(self):
        """Constant-lock de la Tabla 3.2 (Tipo 1): el plateau ag·S·2.5 debe
        cubrir [Tb, Tc] y empezar a decaer en Tc. Verifica S y Tc del dict
        de suelos vía la forma del espectro (W00003 tabla de suelos)."""
        from dynamicsjm.seismology.codes import SeismicCode

        # Suelo B: S=1.20, Tb=0.15, Tc=0.50, Td=2.0 (W00003)
        T = np.array([0.30, 0.50, 0.70])      # plateau, esquina, rama Tc..Td
        _, sa_g = SeismicCode.ec8_elastic_spectrum(ag=0.3, soil="B", periods=T)
        plateau = 0.3 * 1.20 * 2.5            # = 0.9 g
        assert sa_g[0] == pytest.approx(plateau, rel=1e-6)      # en plateau
        assert sa_g[1] == pytest.approx(plateau, rel=1e-6)      # esquina Tc
        # T=0.70 > Tc=0.5 → rama descendente ag·S·2.5·Tc/T
        assert sa_g[2] == pytest.approx(plateau * 0.5 / 0.7, rel=1e-6)


# ---------------------------------------------------------------------------
# 3. N2 / pushover (EC8 Annex B) — ficha W00005 (EC8PO_WS.xlsx)
#    Función: analyze_pushover_n2.  Cláusula: EC8-1 Annex B (método N2)
#
#    NOTA HONESTA: el endpoint dt de la hoja (dm=0.12 m) NO se reproduce con
#    analyze_pushover_n2: la hoja interpola Fy* en el punto de prestaciones
#    (~8200 kN) mientras la función bilineariza con Fy*=F[-1] (cola descendida,
#    5500 kN). Por tanto NO se ancla el endpoint (sería tautológico forzar la
#    tolerancia). Se ancla solo lo que la función produce de verdad y es
#    verificable de forma cerrada: la corrección de período corto B.5.
# ---------------------------------------------------------------------------
class TestPushoverN2ShortPeriodFormula:
    """Constant-lock de la fórmula de demanda EC8 Annex B §B.5 (período corto):

        dt* = (d_et*/qu)·(1 + (qu−1)·Tc/T*)   si T* < Tc

    Se construye un caso controlado donde se conocen qu, T*, Tc y d_et*
    independientemente, y se verifica que analyze_pushover_n2 aplica la
    expresión B.5 (W00005, ec. de corrección de período corto)."""

    def test_short_period_correction_B5(self):
        from dynamicsjm.analysis.pushover import (
            CapacityCurve, PushoverN2Input, analyze_pushover_n2,
        )

        # Curva muy rígida → T* < Tc (activa B.5). Plateau plano (no desciende)
        # para que Fy* = F[-1] sea inequívoco.
        d = np.linspace(0.0, 0.05, 21)
        Fmax = 2000e3
        F = np.where(d < 0.005, d * (Fmax / 0.005), Fmax)
        curve = CapacityCurve(
            displacements_m=tuple(float(x) for x in d),
            base_shears_N=tuple(float(x) for x in F),
        )
        Tc = 0.6

        # Sa alto para garantizar qu = Sa·m*/Fy* > 1 (estructura sub-resistente)
        # manteniendo T* < Tc: así se ACTIVA la rama de amplificación B.5.
        def Sa(T):                       # espectro plano simple (m/s²)
            return 20.0

        inp = PushoverN2Input(
            capacity_curve=curve,
            mode_shape=(0.25, 0.50, 0.75, 1.00),
            masses=(50e3, 50e3, 50e3, 40e3),
            Sa_spectrum=Sa, Tc=Tc,
        )
        res = analyze_pushover_n2(inp)

        # El caso debe entrar en período corto con qu > 1 (rama B.5 activa).
        assert res.is_short_period
        assert res.q_u > 1.0

        # Recalcular la fórmula B.5 con los outputs internos y comparar con
        # d_t_star reportado (independiente del valor concreto de T*, Fy*...).
        expected = (res.d_et_star / res.q_u) * (
            1.0 + (res.q_u - 1.0) * Tc / res.sdof.T_star
        )
        expected = max(expected, res.d_et_star)
        assert res.d_t_star == pytest.approx(expected, rel=1e-9)

    # NOTA: el constant-lock de Γ (φ lineal → Γ=4/3) ya está cubierto por
    # test_pushover_n2.py::test_pushover_n2_gamma_correct_for_linear_shape;
    # no se duplica aquí.


# ---------------------------------------------------------------------------
# 4. DDBD — ficha W00046 (Example FBD/DDBD v2, pórtico RC 6 plantas)
#    Función: design_ddbd.  Cláusula: EC8 §3.2.2.2 (η); Priestley & Calvi 2007
#
#    NOTA HONESTA: el endpoint (Te=1.404 s, Ke=5381 kN/m, Vb=1139 kN) NO se
#    reproduce: design_ddbd usa Δd=Σ(mΔ²)/Σ(mΔ) y un espectro por defecto
#    distinto al de la ficha (Sa,max=13.5, Tc=0.5). Se anclan SOLO los campos
#    que la función reproduce exactamente y que la ficha tabula: perfil modal
#    parabólico, He, Me(=Γ²M*), y ξeq/η (constant-locks de Priestley/EC8).
# ---------------------------------------------------------------------------
class TestDDBD6StoryFrameGolden:
    """W00046: pórtico RC 6 plantas, Mi=70.26 t/planta, h=3 m, frame."""

    N = 6
    MI = 70.26e3                                  # kg/planta (W00046)
    PHI_FICHA = (0.213, 0.407, 0.583, 0.741, 0.880, 1.000)  # W00046 tabla pág.2

    def _result(self, mu=1.147, drift=0.02):
        from dynamicsjm.services.ddbd import design_ddbd, DDBDInput

        z = [3.0 * i for i in range(1, self.N + 1)]
        inp = DDBDInput(
            n_stories=self.N,
            masses=tuple([self.MI] * self.N),
            heights=tuple(z),
            target_drift=drift,
            mu_target=mu,
            building_type="frame",
        )
        return design_ddbd(inp)

    def test_parabolic_mode_shape_W00046(self):
        """Constant-lock del perfil modal parabólico (4/3)(z/H)(1−z/4H) — la
        ficha lo tabula como φ=[0.213…1.0]. Se ancla el delta_profile
        normalizado que devuelve design_ddbd (shape[-1]=1.0 exacto)."""
        res = self._result()
        prof = np.array(res.delta_profile)
        prof_norm = prof / prof[-1]               # normalizado a φ_top=1
        np.testing.assert_allclose(prof_norm, self.PHI_FICHA, atol=1e-3)

    def test_effective_height_He_W00046(self):
        """W00046: He = Σ(mφz)/Σ(mφ) = 12.66 m. Anclado al campo He."""
        res = self._result()
        assert res.He == pytest.approx(12.66, abs=0.02)

    def test_effective_mass_Meff_W00046(self):
        """W00046: Meff = Γ²·M* = 357.3 t (85% del total). El campo Me de
        design_ddbd es Σ(mΔ)²/Σ(mΔ²) = Γ²M* = Meff de la ficha."""
        res = self._result()
        assert res.Me / 1e3 == pytest.approx(357.3, rel=5e-3)

    def test_xi_eq_priestley_W00046(self):
        """Constant-lock Priestley Eq. 3.17a (RC frame):
        ξeq = 0.05 + 0.565·(μ−1)/(μπ). Ficha: μ=1.147 → ξeq=0.073 (W00046)."""
        res = self._result(mu=1.147)
        assert res.xi_eq == pytest.approx(0.073, abs=5e-4)

    def test_eta_damping_EC8_W00046(self):
        """Constant-lock factor η EC8 §3.2.2.2 Eq.3.6: η=√(10/(5+ξ%))≥0.55.
        Ficha: ξeq=7.3% → η=0.902 (W00046). Anclado a _eta_damping (canónico)."""
        from dynamicsjm.services.ddbd import _eta_damping

        eta = _eta_damping(0.073)
        assert eta == pytest.approx(0.902, abs=2e-3)
