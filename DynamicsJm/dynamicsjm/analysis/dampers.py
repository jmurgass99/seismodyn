"""Solver de amortiguadores viscosos dependientes de la velocidad.

Implementa el elemento Maxwell power-law (modelo Kelvin-Voigt no lineal):
    F_damper = C * sign(v) * |v|^alpha

Con alpha=1.0 → linear viscous, alpha<1 (típico 0.3-0.7) → fluid dampers
no lineales como FVD (Fluid Viscous Dampers).

Para uso en time-history MDOF: la fuerza del damper se añade al vector de
fuerzas internas en cada paso del integrador Newmark.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

import numpy as np

logger = logging.getLogger("dynamicsjm")


@dataclass(frozen=True)
class ViscousDamper:
    """Amortiguador viscoso conectado entre dos DOFs.

    F = C * sign(Δv) * |Δv|^alpha   donde Δv = v_j - v_i

    Atributos:
        dof_i: índice de DOF extremo i (0-based)
        dof_j: índice de DOF extremo j (0-based). Para damper a tierra, usar None.
        C: coeficiente de amortiguamiento [N·(s/m)^alpha]
        alpha: exponente de velocidad (1.0 = lineal; 0.3-0.7 = no lineal típico)
    """

    dof_i: int
    dof_j: int | None
    C: float
    alpha: float = 1.0

    def force(self, velocity: np.ndarray) -> float:
        """Fuerza axial del damper para el vector de velocidades global."""
        v_i = float(velocity[self.dof_i])
        v_j = float(velocity[self.dof_j]) if self.dof_j is not None else 0.0
        dv = v_j - v_i
        if dv == 0.0:
            return 0.0
        return self.C * np.sign(dv) * abs(dv) ** self.alpha


def assemble_damper_forces(
    dampers: Iterable[ViscousDamper], velocity: np.ndarray
) -> np.ndarray:
    """Vector global de fuerzas internas de amortiguadores.

    Para cada damper, la fuerza F se aplica como −F en dof_i y +F en dof_j
    (tercera ley de Newton).
    """
    n = len(velocity)
    out = np.zeros(n)
    for d in dampers:
        F = d.force(velocity)
        out[d.dof_i] -= F
        if d.dof_j is not None:
            out[d.dof_j] += F
    return out


def equivalent_damping_ratio(
    C: float, alpha: float, m: float, omega: float, u0: float
) -> float:
    """Razón de amortiguamiento equivalente para un damper power-law sobre un
    SDOF de masa m, frecuencia natural ω, amplitud de respuesta u0.

    Basado en la energía disipada por ciclo:
        ξ_eq = (2/π) * C * |ω·u0|^(α-1) / (m·ω)    (para alpha != 1)
        ξ_eq = C / (2·m·ω)                          (para alpha = 1)
    """
    if alpha == 1.0:
        return C / (2.0 * m * omega)
    return (2.0 / np.pi) * C * (abs(omega * u0)) ** (alpha - 1.0) / (m * omega)
