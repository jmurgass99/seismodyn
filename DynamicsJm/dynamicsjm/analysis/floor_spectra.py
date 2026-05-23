"""
Floor Response Spectra (FRS) — espectros de piso para diseño de equipos
secundarios soportados por la estructura primaria.

Método cascada: calcular aceleraciones absolutas en cada piso bajo el
acelerograma → calcular el espectro de respuesta de cada serie.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FloorSpectrumInput:
    floor_acceleration: np.ndarray   # serie temporal de aceleración total del piso (m/s²)
    dt_s: float
    periods: np.ndarray              # periodos del SDOF secundario
    damping_secondary: float = 0.05


@dataclass(frozen=True)
class FloorSpectrumResult:
    Sa: np.ndarray
    PFA: float                       # Peak Floor Acceleration


def compute_floor_spectrum(inp: FloorSpectrumInput) -> FloorSpectrumResult:
    """Devuelve Sa_floor(T) — espectro de respuesta del piso."""
    try:
        from ..solvers.zoh import zoh_response_spectrum
    except ImportError:
        zoh_response_spectrum = None

    a = np.asarray(inp.floor_acceleration, dtype=float)
    if a.size == 0:
        raise ValueError("floor_acceleration vacía")

    if zoh_response_spectrum is not None:
        result = zoh_response_spectrum(
            a, inp.dt_s, inp.periods, damping=inp.damping_secondary,
        )
        Sa = result["Sa"]
    else:
        # Fallback Newmark si zoh no disponible
        from .. import SDOFSystem
        from ..solvers.direct import DirectSolver
        Sa = np.zeros_like(inp.periods)
        t = np.arange(a.size) * inp.dt_s
        for i, T in enumerate(inp.periods):
            if T <= 0:
                Sa[i] = float(np.max(np.abs(a)))
                continue
            omega = 2 * np.pi / T
            sys = SDOFSystem(mass=1.0, stiffness=omega**2,
                              damping_ratio=inp.damping_secondary)
            u, _, _ = DirectSolver.newmark_beta(sys, t, -a)
            Sa[i] = float(np.max(np.abs(u)) * omega**2)

    PFA = float(np.max(np.abs(a)))
    return FloorSpectrumResult(Sa=Sa, PFA=PFA)


__all__ = ["FloorSpectrumInput", "FloorSpectrumResult", "compute_floor_spectrum"]
