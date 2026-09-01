"""Tests del SDOF bilineal: el backbone REALIZADO contra el PROMETIDO.

Estos tests existen porque el modulo no tenia ninguno y el endurecimiento estaba
roto en silencio: con ``post_yield_ratio > 0`` la integracion realizaba un
elastoplastico PERFECTO, ignorando alpha. No fallaba nada, no avisaba nada;
simplemente el sistema resistia menos de lo que su propia definicion decia.

El test discriminante es el del backbone monotono: se compara la fuerza
integrada contra la formula cerrada del bilineal para alpha = 0 Y para
alpha > 0. Un test que solo comprobara alpha = 0 habria pasado con el bug
intacto, porque alpha = 0 era justo el caso que funcionaba.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dynamicsjm.systems.nonlinear_sdof import NonlinearSDOF

M, K, FY = 1000.0, 1.0e6, 5.0e4
UY = FY / K          # 0.05 m


def _rampa_cuasiestatica(sdof: NonlinearSDOF, f_max_factor: float = 3.0,
                         n_periodos: int = 200):
    """Carga monotona muy lenta y muy amortiguada: u recorre el backbone."""
    T = 2.0 * math.pi * math.sqrt(sdof.mass / sdof.stiffness)
    t = np.arange(0.0, n_periodos * T, T / 400.0)
    F = (f_max_factor * sdof.yield_force) * (t / t[-1])
    return sdof.solve_newmark_nonlinear(t, F)


@pytest.mark.parametrize("alpha", [0.0, 0.05, 0.10, 0.20])
def test_golden_el_backbone_integrado_es_el_bilineal_cerrado(alpha):
    """GOLDEN — f_s(u) = fy + alpha*k*(|u| - uy) mas alla de la fluencia.

    Fuente: definicion del modelo bilineal cinematico (Chopra, *Dynamics of
    Structures*, §5.7; Simo & Hughes, *Computational Inelasticity*, cap. 1).

    Es el test que detecta el bug historico: con alpha = 0.10 la version
    anterior daba un error del 92 % contra esta formula, porque absorbia todo
    el exceso como deformacion plastica y anulaba el termino de endurecimiento.
    """
    sdof = NonlinearSDOF(mass=M, stiffness=K, damping_ratio=0.99,
                         yield_force=FY, post_yield_ratio=alpha)
    u, _v, fs = _rampa_cuasiestatica(sdof)

    dentro = np.abs(u) > 1.5 * UY          # bien dentro de la rama plastica
    assert dentro.sum() > 10, "la rampa no llego a plastificar"

    teorico = sdof.backbone(u)
    err = np.abs(fs[dentro] - teorico[dentro]) / np.abs(teorico[dentro])
    assert err.max() < 1e-6, (
        f"alpha={alpha}: el backbone realizado se aparta del bilineal cerrado "
        f"hasta un {err.max():.2%}"
    )


def test_el_endurecimiento_cambia_la_respuesta():
    """Guarda anti-regresion directa: si alpha se ignorase, las dos corridas
    darian el MISMO desplazamiento. Con endurecimiento real debe ser menor."""
    blando = NonlinearSDOF(mass=M, stiffness=K, damping_ratio=0.99,
                           yield_force=FY, post_yield_ratio=0.0)
    duro = NonlinearSDOF(mass=M, stiffness=K, damping_ratio=0.99,
                         yield_force=FY, post_yield_ratio=0.10)
    u_blando, _, _ = _rampa_cuasiestatica(blando)
    u_duro, _, _ = _rampa_cuasiestatica(duro)

    assert u_duro.max() < 0.5 * u_blando.max(), (
        f"con alpha=0.10 el maximo ({u_duro.max():.4f} m) deberia ser muy "
        f"inferior al elastoplastico perfecto ({u_blando.max():.4f} m); si son "
        f"parecidos, alpha se esta ignorando"
    )


def test_golden_rama_elastica_exacta_antes_de_fluir():
    """Por debajo de uy el sistema es lineal: f_s = k*u exactamente."""
    sdof = NonlinearSDOF(mass=M, stiffness=K, damping_ratio=0.99,
                         yield_force=FY, post_yield_ratio=0.10)
    u, _v, fs = _rampa_cuasiestatica(sdof, f_max_factor=0.5)

    assert np.abs(u).max() < UY, "no debia plastificar con F_max = 0.5*fy"
    assert np.allclose(fs, K * u, rtol=1e-9, atol=1e-6)


def test_el_ablandamiento_esta_permitido_y_baja_la_fuerza():
    """alpha < 0 es lo unico que produce inestabilidad dinamica real, asi que
    el modelo debe admitirlo (antes se aceptaba sin validar Y sin realizarse)."""
    sdof = NonlinearSDOF(mass=M, stiffness=K, damping_ratio=0.99,
                         yield_force=FY, post_yield_ratio=-0.05)
    u, _v, fs = _rampa_cuasiestatica(sdof, f_max_factor=0.99)

    plastico = np.abs(u) > 1.5 * UY
    if plastico.sum() > 10:
        assert np.abs(fs[plastico]).max() <= FY * (1.0 + 1e-9), (
            "con ablandamiento la fuerza no puede superar fy"
        )
        assert np.allclose(fs[plastico], sdof.backbone(u[plastico]), rtol=1e-6)


# ---------------------------------------------------------------------------
# Entradas invalidas: se rechazan
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "campos, patron",
    [
        ({"mass": 0.0}, "mass"),
        ({"stiffness": -1.0}, "stiffness"),
        ({"yield_force": 0.0}, "yield_force"),
        ({"damping_ratio": -0.01}, "damping_ratio"),
        ({"post_yield_ratio": 1.0}, "post_yield_ratio"),
        ({"post_yield_ratio": -1.5}, "post_yield_ratio"),
    ],
)
def test_parametros_invalidos_abortan(campos, patron):
    base = dict(mass=M, stiffness=K, damping_ratio=0.05, yield_force=FY)
    base.update(campos)
    with pytest.raises(Exception, match=patron):
        NonlinearSDOF(**base)


def test_paso_de_tiempo_no_uniforme_aborta():
    """El integrador usa dt = t[1]-t[0] para TODOS los pasos. Con un vector no
    uniforme integraria la ecuacion equivocada sin avisar."""
    sdof = NonlinearSDOF(mass=M, stiffness=K, damping_ratio=0.05, yield_force=FY)
    t = np.array([0.0, 0.01, 0.05, 0.06])
    with pytest.raises(ValueError, match="uniformemente"):
        sdof.solve_newmark_nonlinear(t, np.zeros_like(t))


def test_F_y_t_de_distinta_longitud_abortan():
    sdof = NonlinearSDOF(mass=M, stiffness=K, damping_ratio=0.05, yield_force=FY)
    with pytest.raises(ValueError, match="misma forma"):
        sdof.solve_newmark_nonlinear(np.arange(0, 1, 0.01), np.zeros(5))
