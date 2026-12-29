"""EN 1998-1 §3.2.2.5 y NSR-10 A.2.6: valores calculados a mano desde las expresiones de la norma."""
import numpy as np
import pytest

from seismodyn import SeismicCode
from seismodyn.seismology.codes_multi import design_spectrum

G = 9.80665


def _g(code, a, T, **kw):
    return design_spectrum(code, a, np.atleast_1d(np.asarray(T, float)), **kw) / G


# --- EN 1998-1 §3.2.2.5, a_g = 0,25 g, suelo C (S = 1,15; T_B = 0,2; T_C = 0,6; T_D = 2,0), q = 4
@pytest.mark.parametrize("T, sd", [
    (0.0, 0.191667),   # (3.13): 0,25·1,15·2/3
    (0.1, 0.185677),   # (3.13): 0,2875·(2/3 + 0,5·(0,625 − 2/3))
    (0.4, 0.1796875),  # (3.14): 0,2875·2,5/4
    (1.0, 0.1078125),  # (3.15): 0,1796875·0,6/1,0
    (3.0, 0.05),       # (3.16): 0,02396 < β·a_g = 0,2·0,25
])
def test_ec8_espectro_de_diseno(T, sd):
    assert _g("EU", 0.25, T, soil_class="C", R_or_q=4.0)[0] == pytest.approx(sd, rel=1e-5)
    assert _g("SG", 0.25, T, soil_class="C", R_or_q=4.0)[0] == pytest.approx(sd, rel=1e-5)


def test_ec8_beta_es_configurable_y_q1_sigue_siendo_elastico():
    assert _g("EU", 0.25, 3.0, soil_class="C", R_or_q=4.0, beta=0.0)[0] == pytest.approx(0.0239583, rel=1e-5)
    T = np.array([0.0, 0.1, 0.4, 1.0, 3.0])
    _, elastico = SeismicCode.ec8_elastic_spectrum(0.25, "C", periods=T)
    assert _g("EU", 0.25, T, soil_class="C") == pytest.approx(elastico)


@pytest.mark.parametrize("kw", [{"soil_class": "Z"}, {"soil_class": "C", "R_or_q": 0.5}])
def test_ec8_rechaza_entradas_no_validas(kw):
    with pytest.raises(ValueError):
        _g("EU", 0.25, 1.0, **kw)


# --- NSR-10 A.2.6.1, Aa = Av = 0,25, suelo D (Fa = 1,3; Fv = 1,9): T_0 = 0,1462; T_C = 0,7015; T_L = 4,56 s
@pytest.mark.parametrize("T, sa", [
    (0.05, 0.491776),  # (A.2.6-7): 0,8125·(0,4 + 0,6·0,05/0,146154)
    (0.3, 0.8125),     # (A.2.6-3): 2,5·0,25·1,3
    (2.0, 0.285),      # (A.2.6-1): 1,2·0,25·1,9/2
    (4.0, 0.1425),     # (A.2.6-1): todavía antes de T_L = 2,4·1,9
    (5.0, 0.103968),   # (A.2.6-5): 0,57·4,56/25
])
def test_nsr10_espectro(T, sa):
    _, clase = SeismicCode.nsr10_spectrum(0.25, 0.25, 1.3, 1.9, periods=np.array([T]))
    assert clase[0] == pytest.approx(sa, rel=1e-5)
    assert _g("CO", 0.25, T, soil_class="D")[0] == pytest.approx(sa, rel=1e-5)


@pytest.mark.parametrize("suelo, a, fa, fv", [
    ("C", 0.4, 1.0, 1.4), ("D", 0.1, 1.6, 2.4), ("E", 0.1, 2.5, 3.5), ("E", 0.4, 0.9, 2.4)])
def test_nsr10_multicodigo_usa_las_tablas_de_sitio(suelo, a, fa, fv):
    """Tablas A.2.4-3 y A.2.4-4: Fa y Fv dependen de Aa y Av."""
    meseta, rama = _g("CO", a, [0.3, 3.0], soil_class=suelo)
    assert meseta == pytest.approx(2.5 * a * fa)
    assert rama == pytest.approx(1.2 * a * fv / 3.0)


def test_nsr10_av_distinto_de_aa_e_importancia_y_perfil_f():
    # Bogotá: Aa = 0,15, Av = 0,20, suelo D → Fv(0,20) = 2,0
    sa = _g("CO", 0.15, 1.5, soil_class="D", av_g=0.20, importance=1.25, R_or_q=5.0)[0]
    assert sa == pytest.approx(1.2 * 0.20 * 2.0 * 1.25 / 1.5 / 5.0)
    with pytest.raises(ValueError):
        _g("CO", 0.25, 1.0, soil_class="F")
