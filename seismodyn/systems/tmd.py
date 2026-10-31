"""
Tuned Mass Damper (TMD) — diseño óptimo Den Hartog (1956) para minimizar
la respuesta del sistema principal bajo excitación armónica.

Para excitación sísmica, los óptimos son ligeramente distintos
(Sadek 1997). Esta implementación cubre ambos.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any, Literal


@dataclass(frozen=True)
class TMDInput:
    M_main_kg: float
    K_main_N_per_m: float
    mass_ratio: float = 0.02      # μ = m_TMD / M_main
    target: Literal["harmonic", "seismic"] = "harmonic"


@dataclass(frozen=True)
class TMDResult:
    m_TMD_kg: float
    k_TMD_N_per_m: float
    c_TMD_N_s_per_m: float
    omega_TMD: float
    f_TMD_Hz: float
    xi_TMD_optimal: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "m_TMD_kg": self.m_TMD_kg,
            "k_TMD_N_per_m": self.k_TMD_N_per_m,
            "c_TMD_N_s_per_m": self.c_TMD_N_s_per_m,
            "omega_TMD": self.omega_TMD,
            "f_TMD_Hz": self.f_TMD_Hz,
            "xi_TMD_optimal": self.xi_TMD_optimal,
        }


def design_tmd(inp: TMDInput) -> TMDResult:
    """Diseño óptimo del TMD.

    Den Hartog (harmonic):
        f_opt = 1 / (1 + μ)
        ξ_opt = √(3μ / (8(1+μ)^3))

    Sadek (seismic):
        f_opt = (1 - 0.456·μ)
        ξ_opt = √(μ·(1+μ)) · 0.5 + 0.05
    """
    if inp.M_main_kg <= 0 or inp.K_main_N_per_m <= 0:
        raise ValueError("M_main y K_main deben ser > 0")
    if not (0 < inp.mass_ratio < 0.5):
        raise ValueError("mass_ratio ∈ (0, 0.5)")

    mu = inp.mass_ratio
    omega_main = sqrt(inp.K_main_N_per_m / inp.M_main_kg)

    if inp.target == "harmonic":
        f_opt = 1.0 / (1.0 + mu)
        xi_opt = sqrt(3 * mu / (8 * (1 + mu) ** 3))
    else:  # seismic
        f_opt = 1.0 - 0.456 * mu
        xi_opt = 0.5 * sqrt(mu * (1 + mu)) + 0.05

    m_TMD = mu * inp.M_main_kg
    omega_TMD = f_opt * omega_main
    k_TMD = m_TMD * omega_TMD ** 2
    c_TMD = 2.0 * xi_opt * m_TMD * omega_TMD
    f_Hz = omega_TMD / (2 * 3.141592653589793)

    return TMDResult(
        m_TMD_kg=m_TMD, k_TMD_N_per_m=k_TMD, c_TMD_N_s_per_m=c_TMD,
        omega_TMD=omega_TMD, f_TMD_Hz=f_Hz, xi_TMD_optimal=xi_opt,
    )


__all__ = ["TMDInput", "TMDResult", "design_tmd"]
