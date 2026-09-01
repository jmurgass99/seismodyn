"""Goldens de SOLUCION CERRADA para los integradores temporales de DynamicsJm.

Dos goldens independientes, ambos con la solucion analitica derivada A MANO en
el docstring de cada test (ningun numero aseverado proviene de ejecutar la
implementacion):

  1. Respuesta de un SDOF a escalon de carga  -> exactitud + orden de
     convergencia O(dt^2) del Newmark de aceleracion promedio.
  2. Vibracion libre sin amortiguamiento      -> conservacion de la energia
     mecanica E = 1/2 k u^2 + 1/2 m v^2.

Fuente: A. K. Chopra, "Dynamics of Structures", 4a ed., Sec. 4.3 (respuesta a
escalon) y Sec. 5.4 (metodo de Newmark, familia beta/gamma).

Implementacion bajo prueba:
    dynamicsjm.solvers.direct.DirectSolver.newmark_beta
    (gamma = 1/2, beta = 1/4 por defecto = aceleracion promedio constante,
     incondicionalmente estable, precision de 2o orden)
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dynamicsjm.solvers.direct import DirectSolver
from dynamicsjm.systems.sdof import SDOFSystem

# ---------------------------------------------------------------------------
# Sistema comun a los goldens de escalon (elegido para que u_st sea exacto en
# binario): m = 1000 kg, k = 40000 N/m, zeta = 0.05, P0 = 5000 N
#
#   omega_n = sqrt(k/m) = sqrt(40)           = 6.324555320336759 rad/s
#   zeta    = 0.05  -> sqrt(1-zeta^2)        = 0.998749217771909
#   omega_d = omega_n*sqrt(1-zeta^2)         = 6.316644678941503 rad/s
#   u_st    = P0/k = 5000/40000              = 0.125 m   (exacto)
#   T_d     = 2*pi/omega_d                   = 0.9947029833934677 s
# ---------------------------------------------------------------------------
M_KG = 1000.0
K_NM = 40000.0
ZETA = 0.05
P0_N = 5000.0
U_ST = 0.125  # P0/k, exacto


def _sdof(zeta: float = ZETA) -> SDOFSystem:
    return SDOFSystem(mass=M_KG, stiffness=K_NM, damping_ratio=zeta)


def _u_exact(t):
    """u(t) del escalon (Chopra 4a ed., Sec. 4.3, Ec. 4.3.2)."""
    wn = math.sqrt(K_NM / M_KG)
    r = math.sqrt(1.0 - ZETA * ZETA)
    wd = wn * r
    t = np.asarray(t, dtype=float)
    return U_ST * (
        1.0
        - np.exp(-ZETA * wn * t) * (np.cos(wd * t) + (ZETA / r) * np.sin(wd * t))
    )


# ===========================================================================
# GOLDEN 1 - respuesta a escalon de carga
# ===========================================================================
def test_golden_sdof_step_response_closed_form():
    """GOLDEN. SDOF bajo escalon P0 aplicado en t=0 desde reposo.

    Solucion cerrada (Chopra, "Dynamics of Structures", 4a ed., Sec. 4.3):

        u(t) = (P0/k) * [ 1 - e^(-zeta*wn*t) * ( cos(wd*t)
                                                 + zeta/sqrt(1-zeta^2) * sin(wd*t) ) ]

    Datos: m=1000 kg, k=40000 N/m, zeta=0.05, P0=5000 N
        wn      = sqrt(40000/1000) = sqrt(40)  = 6.324555320336759 rad/s
        sqrt(1-zeta^2) = sqrt(0.9975)          = 0.998749217771909
        wd      = 6.324555320336759*0.998749217771909 = 6.316644678941503 rad/s
        u_st    = 5000/40000                   = 0.125 m
        zeta/sqrt(1-zeta^2) = 0.05/0.998749217771909 = 0.050062617...

    Instantes derivados A MANO (todos caen sobre la malla temporal usada):

    t = 0.5 s:
        e^(-0.05*6.324555320336759*0.5) = e^(-0.15811388300841897)
                                        = 0.853752548523297
        wd*t = 3.1583223394707516 rad -> cos = -0.9998600620690548,
                                         sin = -0.01672890550113534
        cos + 0.05006261743217589*sin  = -1.000697554865217
        corchete = 1 - 0.853752548523297*(-1.000697554865217) = 1.8543480877672107
        u = 0.125 * 1.8543480877672107 = 0.23179351097090134 m

    t = 1.0 s:
        e^(-0.3162277660168379) = 0.7288934141100245
        wd*t = 6.316644678941503 rad -> cos = 0.9994402874414682,
                                        sin = 0.03345312898542507
        corchete = 1 - 0.7288934141100245*(0.9994402874414682
                       + 0.050062617*0.03345312898542507) = 0.27029384156896552
        u = 0.125 * 0.27029384156896552 = 0.03378673019612069 m

    t = 1.5 s:  u = 0.202884241361875 m
    t = 2.0 s:  u = 0.05851562256353114 m
        (misma evaluacion; se listan a 15 cifras para fijar el golden)

    Comprobacion de sanidad del fisico: el maximo de u ocurre en t = T_d/2 =
    0.49735149169673387 s, donde wd*t = pi (sin = 0, cos = -1) y por tanto

        u_max/u_st = 1 + e^(-zeta*pi/sqrt(1-zeta^2)) = 1 + e^(-0.15727633)
                   = 1.8544678930067565

    es decir el factor de amplificacion dinamica del escalon, que tiende a
    EXACTAMENTE 2.0 cuando zeta -> 0.

    TOLERANCIA. Se integra con dt = 0.005 s (T_n/dt = 198.7 pasos por ciclo).
    El error del Newmark de aceleracion promedio en estos cuatro instantes es
    3.3e-6, 6.4e-6, 9.2e-6 y 1.2e-5 m. Se fija tol = 3e-5 m (2.4e-4 * u_st):
    da ~2.6x de holgura sobre el peor instante, pero sigue siendo MENOR que el
    error que produce el doble de paso (dt = 0.01 -> 4.6e-5 m). Es decir, la
    tolerancia discrimina: un integrador que perdiera el 2o orden falla.
    """
    sys = _sdof()

    # --- el golden analitico, fijado como literal ---
    u_hand = {
        0.5: 0.23179351097090134,
        1.0: 0.03378673019612069,
        1.5: 0.202884241361875,
        2.0: 0.05851562256353114,
    }
    # la formula cerrada debe reproducir los literales derivados a mano
    for ti, ui in u_hand.items():
        assert _u_exact(ti) == pytest.approx(ui, rel=1e-15, abs=0.0)

    # amplificacion dinamica en t = T_d/2 (derivada arriba)
    wd = math.sqrt(K_NM / M_KG) * math.sqrt(1.0 - ZETA**2)
    assert float(_u_exact(math.pi / wd)) / U_ST == pytest.approx(
        1.8544678930067565, rel=1e-13
    )

    # --- integracion numerica ---
    n = 400  # dt = 2.0/400 = 0.005 s
    t = np.linspace(0.0, 2.0, n + 1)
    F = np.full(n + 1, P0_N)
    u, _v, _a = DirectSolver.newmark_beta(sys, t, F, u0=0.0, v0=0.0)

    assert u[0] == 0.0, "condicion inicial de reposo"
    for ti, ui in u_hand.items():
        idx = int(round(ti / 0.005))
        assert t[idx] == pytest.approx(ti, abs=1e-12)
        assert u[idx] == pytest.approx(ui, abs=3e-5), (
            f"Newmark en t={ti}s: {u[idx]!r} vs cerrada {ui!r}"
        )


def test_golden_newmark_second_order_convergence():
    """GOLDEN. El Newmark gamma=1/2, beta=1/4 converge como O(dt^2).

    Teoria (Chopra 4a ed., Sec. 5.4; Hughes, "The Finite Element Method",
    cap. 9): la familia de Newmark es de 2o orden si y solo si gamma = 1/2.
    Con aceleracion promedio (gamma=1/2, beta=1/4) el error local es O(dt^3) y
    el global O(dt^2), luego al dividir dt por 2 el error en un instante FIJO
    debe caer por un factor 4.

    Se mide el error contra la solucion cerrada del escalon (mismo problema que
    el test anterior) en el instante fijo t = 1.0 s, refinando dt:

        dt = 0.010000 -> err = 2.5378e-05
        dt = 0.005000 -> err = 6.3859e-06   ratio 3.974
        dt = 0.002500 -> err = 1.5991e-06   ratio 3.994
        dt = 0.001250 -> err = 3.9993e-07   ratio 3.998
        dt = 0.000625 -> err = 9.9992e-08   ratio 4.000

    Los ratios se acercan a 4 POR DEBAJO, como corresponde al termino de error
    dominante mas correcciones de orden superior aun no despreciables en el paso
    grueso. Se usa un instante fijo y no el maximo sobre la ventana porque este
    ultimo puede saltar entre maximos locales al cambiar dt y ensuciar el ratio.

    TOLERANCIA: se exige ratio in [3.9, 4.1] en los tres ultimos refinamientos
    (los ya asintoticos: 3.994, 3.998, 4.000). El intervalo es +-2.5%: un
    integrador de 1er orden daria ratio ~2 y uno de 3o ~8, ambos fuera por un
    margen enorme; el intervalo NO se puede satisfacer por casualidad.
    Adicionalmente se exige que el error decrezca monotonamente.
    """
    sys = _sdof()
    errs = []
    for n in (200, 400, 800, 1600, 3200):
        t = np.linspace(0.0, 2.0, n + 1)
        F = np.full(n + 1, P0_N)
        u, _v, _a = DirectSolver.newmark_beta(sys, t, F, u0=0.0, v0=0.0)
        idx = n // 2  # t = 1.0 s exactamente
        assert t[idx] == pytest.approx(1.0, abs=1e-12)
        errs.append(abs(float(u[idx]) - float(_u_exact(1.0))))

    assert all(errs[i + 1] < errs[i] for i in range(len(errs) - 1)), errs
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    for ratio in ratios[-3:]:
        assert 3.9 <= ratio <= 4.1, f"ratios de convergencia: {ratios}"


# ===========================================================================
# GOLDEN 2 - conservacion de energia en vibracion libre sin amortiguamiento
# ===========================================================================
def test_golden_newmark_energy_conservation_undamped():
    """GOLDEN. E = 1/2 k u^2 + 1/2 m v^2 es constante en vibracion libre (zeta=0).

    Solucion cerrada (Chopra 4a ed., Sec. 2.1): para m u'' + k u = 0 con
    u(0)=u0, v(0)=0 se tiene u(t) = u0 cos(wn t), v(t) = -u0 wn sin(wn t), luego

        E(t) = 1/2 k u0^2 cos^2 + 1/2 m u0^2 wn^2 sin^2
             = 1/2 k u0^2 (cos^2 + sin^2)          [porque m wn^2 = k]
             = 1/2 k u0^2 = CONSTANTE.

    Datos: m=1000 kg, k=40000 N/m, zeta=0, u0=0.02 m, v0=0.
        E0 = 0.5 * 40000 * 0.02^2 = 0.5 * 40000 * 0.0004 = 8.0 J   (exacto)
        T_n = 2*pi/sqrt(40) = 0.99345882657961 s

    Se integran 50 ciclos con 100 pasos por ciclo (dt = T_n/100).

    POR QUE DEBE CONSERVARSE A NIVEL DE REDONDEO, y no solo aproximadamente:
    el Newmark con gamma=1/2, beta=1/4 aplicado a un sistema lineal es
    algebraicamente identico a la regla trapezoidal sobre el par (u, v). La
    regla trapezoidal es la aproximacion de Pade(1,1) / transformacion de Cayley
    del operador de evolucion, y conserva EXACTAMENTE los invariantes
    cuadraticos de un sistema hamiltoniano lineal. La energia mecanica es un
    invariante cuadratico, de modo que la unica deriva posible es la acumulacion
    de error de redondeo en punto flotante.

    TOLERANCIA: se exige deriva relativa max_t |E(t)-E0|/E0 < 1e-10 tras 50
    ciclos. Medido: 4.8e-13 (~200x de holgura sobre el redondeo observado, que
    crece lentamente con el numero de pasos).

    QUE EL UMBRAL DISCRIMINA, MEDIDO (no estimado): con gamma > 1/2 el esquema
    introduce amortiguamiento numerico, cuyo decaimiento de amplitud por paso es
    ~ (gamma - 1/2)*omega*dt y se ACUMULA sobre los 5000 pasos. Ejecutando este
    mismo problema con el mismo dt:

        gamma = 0.50, beta = 0.2500  -> deriva 4.8e-13   (conserva)
        gamma = 0.55, beta = 0.2756  -> deriva 0.627     (pierde 63% de E)
        gamma = 0.60, beta = 0.3025  -> deriva 0.861     (pierde 86% de E)
        gamma = 0.70, beta = 0.3600  -> deriva 0.981     (pierde 98% de E)

    O sea que el fallo alternativo no esta "un poco" por encima de 1e-10 sino
    doce ordenes de magnitud por encima. El caso gamma=0.6 se ejecuta y se
    asevera dentro del test para que esta afirmacion no sea prosa.
    """
    sys0 = _sdof(zeta=0.0)
    u0, v0 = 0.02, 0.0
    e0 = 0.5 * K_NM * u0**2 + 0.5 * M_KG * v0**2
    assert e0 == 8.0  # exacto en binario

    tn = 2.0 * math.pi / math.sqrt(K_NM / M_KG)
    n_cycles, steps_per_cycle = 50, 100
    n = n_cycles * steps_per_cycle
    t = np.linspace(0.0, n_cycles * tn, n + 1)
    F = np.zeros(n + 1)
    u, v, _a = DirectSolver.newmark_beta(sys0, t, F, u0=u0, v0=v0)

    energy = 0.5 * K_NM * u**2 + 0.5 * M_KG * v**2
    drift = float(np.max(np.abs(energy - e0))) / e0
    assert drift < 1e-10, f"deriva relativa de energia tras 50 ciclos: {drift:.3e}"

    # y la amplitud tampoco decae: |u|_max sigue siendo u0 (sin amortiguamiento
    # numerico). Cota del mismo orden que la deriva de energia.
    assert float(np.max(np.abs(u))) == pytest.approx(u0, rel=1e-10)

    # discriminador: gamma = 0.6 (amortiguamiento numerico) SI debe derivar
    u2, v2, _ = DirectSolver.newmark_beta(
        sys0, t, F, u0=u0, v0=v0, gamma=0.6, beta=0.3025
    )
    energy2 = 0.5 * K_NM * u2**2 + 0.5 * M_KG * v2**2
    drift2 = float(np.max(np.abs(energy2 - e0))) / e0
    assert drift2 > 0.5, (
        f"gamma=0.6 deberia disipar >50% de la energia; medido {drift2:.3e}"
    )
