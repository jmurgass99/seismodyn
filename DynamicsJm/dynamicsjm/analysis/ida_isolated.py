"""DJ-006: IDA con sistema aislado sismicamente.

Integra ``systems.isolators.ElastomericIsolator`` con el framework de IDA
para resolver sistemas 2-DOF (aislador + superestructura) bajo registros
escalados.

El aislador se modela con su rigidez efectiva lineal-equivalente (K_eff) y
amortiguamiento efectivo (beta_eff) segun AASHTO/EC8. El sistema resultante
es un 2-DOF:

    DOF 0 : masa de la base + aislador (nivel de aislacion)
    DOF 1 : masa de la superestructura

Para estructuras con mas pisos, la superestructura se condensa a un SDOF
equivalente (primer modo).

El output es una curva IDA clasica: IM (PGA o Sa) vs EDP (drift, accel).
"""
from __future__ import annotations

import logging
from math import pi
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.linalg import eigh

from ..solvers.direct import DirectSolver
from ..systems.isolators import GRAVITY, ElastomericIsolator, IsolatorBilinearProps
from ..systems.mdof import MDOFSystem

logger = logging.getLogger("dynamicsjm.ida_isolated")


def _build_isolated_2dof(
    m_super: float,
    k_super: float,
    zeta_super: float,
    isolator_props: IsolatorBilinearProps,
    m_base: float | None = None,
) -> MDOFSystem:
    """Construye un MDOFSystem 2-DOF: aislador (DOF-0) + superestructura (DOF-1).

    Args:
        m_super: masa de la superestructura [kg].
        k_super: rigidez lateral de la superestructura [N/m].
        zeta_super: razon de amortiguamiento de la superestructura.
        isolator_props: propiedades bilineales del aislador (se usa K_eff y
            damping_eff para el modelo lineal-equivalente).
        m_base: masa de la losa de base / capitel del aislador [kg].
            Si None, se toma 5% de m_super (estimacion conservadora).

    Returns:
        MDOFSystem de 2 DOFs con amortiguamiento de Rayleigh ajustado.
    """
    if m_base is None:
        m_base = 0.05 * m_super

    M = np.diag([m_base, m_super])

    K_iso = isolator_props.K_eff
    K = np.array([
        [K_iso + k_super, -k_super],
        [-k_super, k_super],
    ])

    system = MDOFSystem(mass_matrix=M, stiffness_matrix=K)

    # Amortiguamiento: combinar damping_eff del aislador con zeta_super
    # usando Rayleigh con los dos modos propios.
    eigenvalues, _ = eigh(K, M)
    omegas = np.sqrt(np.maximum(eigenvalues, 0.0))
    if omegas[0] > 0 and omegas[1] > 0:
        # El aislador domina el primer modo -> usar su damping
        # La superestructura domina el segundo modo -> usar zeta_super
        zeta1 = max(isolator_props.damping_eff, 0.02)  # minimo 2%
        zeta2 = zeta_super
        system.compute_rayleigh_damping(zeta1, zeta2, omegas[0], omegas[1])
    else:
        system.damping_matrix = np.zeros((2, 2))

    return system


def _extract_edp(
    u: np.ndarray,
    a: np.ndarray,
    dt: float,
    story_height: float = 3.0,
) -> Dict[str, float]:
    """Extrae EDP (drift, accel) del resultado de un analisis time-history 2-DOF.

    Args:
        u: desplazamientos (n_steps x 2).
        a: aceleraciones (n_steps x 2).
        dt: paso de tiempo [s].
        story_height: altura de entrepiso [m] para normalizar drift.

    Returns:
        dict con ``drift_iso`` (deformacion del aislador / story_height),
        ``drift_super`` (drift de la superestructura), ``accel_super``
        (aceleracion maxima de la superestructura en m/s^2),
        ``disp_iso`` (desplazamiento maximo del aislador en m).
    """
    # u[:, 0] = desplazamiento de la base (aislador)
    # u[:, 1] = desplazamiento de la superestructura
    disp_iso = np.max(np.abs(u[:, 0]))
    drift_super = np.max(np.abs(u[:, 1] - u[:, 0])) / story_height
    drift_iso = disp_iso / story_height
    accel_super = np.max(np.abs(a[:, 1]))

    return {
        "drift_iso": float(drift_iso),
        "drift_super": float(drift_super),
        "accel_super": float(accel_super),
        "disp_iso": float(disp_iso),
    }


def run_ida_isolated(
    m_super: float,
    k_super: float,
    zeta_super: float,
    isolator: ElastomericIsolator,
    W_iso: float,
    target_period: float,
    record: np.ndarray,
    dt: float,
    im_range: List[float],
    design_displacement: float,
    story_height: float = 3.0,
    m_base: float | None = None,
    collapse_drift: float = 0.04,
) -> Dict[str, Any]:
    """Ejecuta un IDA para un sistema aislado 2-DOF.

    Para cada nivel de IM (PGA en g), escala el registro y resuelve la
    respuesta time-history del sistema 2-DOF (aislador + superestructura)
    mediante Newmark-beta.

    Args:
        m_super: masa de la superestructura [kg].
        k_super: rigidez lateral de la superestructura [N/m].
        zeta_super: razon de amortiguamiento de la superestructura.
        isolator: instancia de ``ElastomericIsolator``.
        W_iso: peso soportado por el aislador [N] (para calibrar K_eff).
        target_period: periodo objetivo del aislador [s].
        record: acelerograma del suelo (m/s^2).
        dt: paso de tiempo del registro [s].
        im_range: lista de PGA [g] a evaluar.
        design_displacement: desplazamiento de diseno D_d del aislador [m].
            OBLIGATORIO: depende del espectro del emplazamiento. Antes se
            sintetizaba dentro de `bilinear_for` suponiendo S_a = 0.4g, de modo
            que el beta_eff del aislador —y con el toda la respuesta del IDA—
            descansaba sobre un dato inventado que nadie habia pedido.
        story_height: altura de entrepiso [m].
        m_base: masa de la losa de base [kg]. Si None, 5% de m_super.
        collapse_drift: drift limite para declarar colapso numerico.

    Returns:
        dict con keys:
            ``im_array``   : np.ndarray de PGA evaluados [g]
            ``drift_super`` : np.ndarray de max drift superestructura
            ``drift_iso``  : np.ndarray de max drift aislador
            ``accel_super`` : np.ndarray de max aceleracion superestructura [m/s^2]
            ``disp_iso``   : np.ndarray de max desp. aislador [m]
            ``steps``      : lista de dicts con EDP de cada step
            ``collapsed``  : bool, True si algun step supero collapse_drift
    """
    # Calibrar aislador
    props = isolator.bilinear_for(W_iso, target_period, design_displacement)

    # Construir sistema 2-DOF
    system = _build_isolated_2dof(
        m_super=m_super,
        k_super=k_super,
        zeta_super=zeta_super,
        isolator_props=props,
        m_base=m_base,
    )

    original_pga = float(np.max(np.abs(record)))
    if original_pga == 0:
        raise ValueError("El registro tiene PGA = 0; no se puede escalar")

    t = np.arange(len(record)) * dt
    n_dof = 2
    influence_vec = np.ones(n_dof)

    steps: List[Dict[str, Any]] = []
    collapsed = False

    for pga in im_range:
        scale = (pga * GRAVITY) / original_pga
        scaled = record * scale

        # Fuerza: F = -M * {1} * ag(t)
        F = -system.mass_matrix @ np.outer(scaled, influence_vec).T
        F = F.T  # (n_steps, n_dof)

        u, v, a = DirectSolver.solve_mdof_newmark(system, t, F)

        edp = _extract_edp(u, a, dt, story_height)
        edp["pga"] = float(pga)
        steps.append(edp)

        if edp["drift_super"] > collapse_drift:
            logger.warning(
                "Colapso numerico sistema aislado a PGA = %.3fg (drift=%.4f)",
                pga, edp["drift_super"],
            )
            collapsed = True
            break

    return {
        "im_array": np.array([s["pga"] for s in steps]),
        "drift_super": np.array([s["drift_super"] for s in steps]),
        "drift_iso": np.array([s["drift_iso"] for s in steps]),
        "accel_super": np.array([s["accel_super"] for s in steps]),
        "disp_iso": np.array([s["disp_iso"] for s in steps]),
        "steps": steps,
        "collapsed": collapsed,
    }


def run_ida_fixed_base(
    m_super: float,
    k_super: float,
    zeta_super: float,
    record: np.ndarray,
    dt: float,
    im_range: List[float],
    story_height: float = 3.0,
    collapse_drift: float = 0.04,
) -> Dict[str, Any]:
    """IDA para sistema de base fija SDOF (para comparacion con aislado).

    Construye un SDOF con masa ``m_super`` y rigidez ``k_super``, resuelve
    Newmark-beta, y extrae drift como desp_max / story_height.
    """
    from ..systems.sdof import SDOFSystem

    omega = np.sqrt(k_super / m_super)
    sys_sdof = SDOFSystem(mass=m_super, stiffness=k_super, damping_ratio=zeta_super)

    original_pga = float(np.max(np.abs(record)))
    if original_pga == 0:
        raise ValueError("El registro tiene PGA = 0; no se puede escalar")

    t = np.arange(len(record)) * dt

    steps: List[Dict[str, Any]] = []
    collapsed = False

    for pga in im_range:
        scale = (pga * GRAVITY) / original_pga
        scaled = record * scale
        F = -m_super * scaled

        u, v, a = DirectSolver.newmark_beta(sys_sdof, t, F)

        drift = float(np.max(np.abs(u))) / story_height
        accel = float(np.max(np.abs(a)))
        edp = {
            "pga": float(pga),
            "drift_super": drift,
            "accel_super": accel,
            "disp_max": float(np.max(np.abs(u))),
        }
        steps.append(edp)

        if drift > collapse_drift:
            collapsed = True
            break

    return {
        "im_array": np.array([s["pga"] for s in steps]),
        "drift_super": np.array([s["drift_super"] for s in steps]),
        "accel_super": np.array([s["accel_super"] for s in steps]),
        "steps": steps,
        "collapsed": collapsed,
    }


__all__ = [
    "run_ida_isolated",
    "run_ida_fixed_base",
]
