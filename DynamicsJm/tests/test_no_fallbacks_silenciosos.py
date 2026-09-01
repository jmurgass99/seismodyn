"""Los aisladores y el solver ZOH no sustituyen datos ausentes por valores creibles.

Cuatro defectos del mismo patron, corregidos y fijados aqui. Todos compartian la
forma prohibida por la regla 1 de la campana: cuando falta un dato o cae fuera de
rango, se devolvia un numero PLAUSIBLE en vez de declararlo.

El caso mas caro no era ninguno de los cuatro, sino un quinto que se descubrio
al escribirlos: el convenio de rigideces del LRB estaba invertido.
"""
from __future__ import annotations

from math import pi

import numpy as np
import pytest

from dynamicsjm.solvers.zoh import zoh_response_spectrum, zoh_sdof
from dynamicsjm.systems.isolators import ElastomericIsolator


def _iso() -> ElastomericIsolator:
    return ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)


# ---------------------------------------------------------------------------
# Convenio LRB
# ---------------------------------------------------------------------------
def test_golden_convenio_lrb_GA_sobre_Tr_es_la_rigidez_POST_fluencia():
    """G*A/T_r es la rigidez del CAUCHO, es decir la POST-fluencia K_d.

    La rigidez inicial K_u la aporta el nucleo de plomo y es mayor. Antes estaba
    al reves, y la consecuencia se mide en el desplazamiento de fluencia:

        convenio invertido -> D_y = 55.3 mm
        convenio correcto  -> D_y =  5.5 mm

    El plomo de un LRB fluye entre 5 y 25 mm (AASHTO Guide Spec. for Seismic
    Isolation Design; Naeim & Kelly, "Design of Seismic Isolated Structures").
    55 mm no es fluencia de plomo: es deformacion de caucho. Con el convenio
    invertido, las `etabs_link_properties` salian con las dos rigideces
    intercambiadas.
    """
    iso = _iso()
    props = iso.bilinear_for(W=1000e3, target_period=2.5, design_displacement=0.25)

    K_caucho = iso.geometry.horizontal_stiffness
    assert props.K_initial == pytest.approx(K_caucho / iso.post_yield_ratio, rel=1e-12)
    assert props.K_initial > K_caucho, "la rigidez inicial debe superar a la del caucho"

    D_y = props.Q_d / (props.K_initial - K_caucho)
    assert 0.005 <= D_y <= 0.025, f"D_y = {D_y * 1000:.1f} mm fuera de 5-25 mm"


# ---------------------------------------------------------------------------
# D_d no se fabrica
# ---------------------------------------------------------------------------
def test_el_desplazamiento_de_diseno_es_obligatorio():
    """Antes, si faltaba D_d se sintetizaba con S_a = 0.4g supuesto, y el
    beta_eff resultante salia como si fuera un dato del usuario."""
    with pytest.raises(ValueError, match="design_displacement"):
        _iso().bilinear_for(W=1000e3, target_period=2.5)


def test_desplazamiento_de_diseno_no_positivo_se_rechaza():
    with pytest.raises(ValueError):
        _iso().bilinear_for(W=1000e3, target_period=2.5, design_displacement=0.0)


# ---------------------------------------------------------------------------
# beta_eff: None, no 0.0
# ---------------------------------------------------------------------------
def test_amortiguamiento_no_calculable_es_None_no_cero():
    """Si D_d <= D_y el aislador no ha fluido y beta_eff no esta definido.

    Devolver 0.0 lo hacia indistinguible de "no amortigua", que es un valor de
    ingenieria creible y falso.
    """
    iso = _iso()
    props = iso.bilinear_for(W=1000e3, target_period=2.5,
                             design_displacement=0.001)   # 1 mm << D_y
    assert props.damping_eff is None


def test_amortiguamiento_calculable_tiene_valor_fisico():
    """Guarda contra falsos positivos: cuando SI es calculable, hay numero."""
    props = _iso().bilinear_for(W=1000e3, target_period=2.5,
                                design_displacement=0.25)
    assert props.damping_eff is not None
    assert 0.0 < props.damping_eff < 0.40


# ---------------------------------------------------------------------------
# ZOH: sin saturacion silenciosa de zeta
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("damping", [1.0, 1.5, 5.0, -0.1])
def test_zoh_rechaza_amortiguamiento_fuera_del_rango_subamortiguado(damping):
    """Antes: `z = zeta if zeta < 0.999 else 0.999`.

    Con zeta = 5 devolvia numeros plausibles calculados para zeta = 0.999, es
    decir, la respuesta de OTRO sistema. El nucleo resuelve la forma
    subamortiguada y no es aplicable a zeta >= 1.
    """
    ag = np.zeros(50)
    with pytest.raises(ValueError, match="subamortiguado"):
        zoh_sdof(ag, dt=0.01, period=1.0, damping=damping)
    with pytest.raises(ValueError, match="subamortiguado"):
        zoh_response_spectrum(ag, dt=0.01, periods=np.array([0.5, 1.0]),
                              damping=damping)


def test_zoh_acepta_el_rango_valido():
    """Guarda contra falsos positivos: el camino normal sigue funcionando."""
    ag = np.zeros(50)
    for z in (0.0, 0.02, 0.05, 0.30, 0.99):
        out = zoh_sdof(ag, dt=0.01, period=1.0, damping=z)
        assert out["u"].shape == ag.shape


def test_golden_zoh_escalon_sin_amortiguamiento():
    """Con zeta = 0 y escalon, u_max = 2*u_st exacto (Chopra, cap. 4).

    Verifica que quitar la saturacion no rompio el caso limite zeta = 0, que es
    justo el borde opuesto del rango.
    """
    dt = 0.001
    T = 1.0
    omega_n = 2.0 * pi / T
    n = int(3 * T / dt)
    ag = np.full(n, -1.0)          # escalon: -ag = +1 m/s^2
    out = zoh_sdof(ag, dt=dt, period=T, damping=0.0)
    u_st = 1.0 / omega_n ** 2
    assert float(np.max(out["u"])) == pytest.approx(2.0 * u_st, rel=1e-4)
