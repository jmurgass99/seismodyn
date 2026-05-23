"""Servicios de control estructural: TMD, LRB, dampers viscosos."""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TMDInput:
    """Parámetros de un Tuned Mass Damper."""
    primary_mass: float
    primary_omega: float
    mass_ratio: float = 0.02
    damping_ratio: float = 0.05


@dataclass(frozen=True)
class TMDDesign:
    mass: float
    stiffness: float
    damping: float
    optimal_freq_ratio: float


def design_tmd(inp: TMDInput) -> TMDDesign:
    """Diseña un TMD usando criterio Den Hartog."""
    mu = inp.mass_ratio
    f_opt = 1.0 / (1.0 + mu)
    xi_opt = np.sqrt(3 * mu / (8 * (1 + mu) ** 3))
    md = mu * inp.primary_mass
    wd = f_opt * inp.primary_omega
    kd = md * wd ** 2
    cd = 2 * xi_opt * md * wd
    return TMDDesign(mass=md, stiffness=kd, damping=cd,
                      optimal_freq_ratio=f_opt)


@dataclass(frozen=True)
class ViscousDamperSpec:
    """Especificación de un damper viscoso power-law."""
    C: float
    alpha: float = 1.0


def equivalent_damping_for_sdof(spec: ViscousDamperSpec, *, m: float,
                                  omega: float, u0: float) -> float:
    """Razón de amortiguamiento equivalente de un damper sobre SDOF."""
    from dynamicsjm.analysis.dampers import equivalent_damping_ratio
    return equivalent_damping_ratio(spec.C, spec.alpha, m, omega, u0)
