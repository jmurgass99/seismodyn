"""PBSD (Performance-Based Seismic Design) public facade.

Exposes bilinearization and N2 Pushover algorithms using book-level
examples (e.g. Fajfar, Priestley, Calvi & Kowalsky) to verify exact
numerical equivalence of equal energy displacement capacity.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable

import numpy as np

from dynamicsjm.analysis.pushover import (
    CapacityCurve,
    PushoverN2Input,
    PushoverN2Result,
    analyze_pushover_n2,
    _bilinearize_equal_energy,
)


@dataclass(frozen=True)
class BilinearCapacity:
    """Idealización bilineal de la curva de capacidad (Método N2)."""
    Fy: float       # fuerza de fluencia equivalente
    Dy: float       # desplazamiento de fluencia
    Du: float       # desplazamiento último (fin de la curva)
    ke: float       # rigidez elástica = Fy/Dy
    kp: float       # rigidez post-fluencia (0 → elasto-plástico perfecto)
    mu: float       # ductilidad disponible = Du/Dy


def bilinearize_capacity(displacements, forces) -> BilinearCapacity:
    """Fachada pública: bilineariza por igual energía y devuelve Fy, ke, μ, kp.

    Reutiliza el algoritmo equal-energy validado de `analysis.pushover` y
    añade la ductilidad (μ = Du/Dy) y la rigidez post-fluencia (kp = 0 en la
    idealización elasto-plástica perfecta del Método N2, EC8 Annex B).
    """
    D = np.asarray(displacements, dtype=float)
    F = np.asarray(forces, dtype=float)
    if D.size < 3 or F.size < 3:
        raise ValueError("se requieren al menos 3 puntos de curva")
    if D.size != F.size:
        raise ValueError("displacements y forces deben tener igual longitud")
    Dy, Fy, ke = _bilinearize_equal_energy(D, F)
    Du = float(D[-1])
    return BilinearCapacity(Fy=Fy, Dy=Dy, Du=Du, ke=ke, kp=0.0, mu=Du / Dy)


class PerformanceBasedDesignFacade:
    """High-level facade for performance-based seismic design (PBSD)."""

    @staticmethod
    def bilinearize_capacity_curve(
        displacements_m: list[float] | np.ndarray,
        base_shears_N: list[float] | np.ndarray,
    ) -> tuple[float, float, float]:
        """Bilinealización de una curva de capacidad por el criterio de igual energía.

        Retorna: (Dy_star, Fy_star, k_star)
        """
        d = np.asarray(displacements_m, dtype=float)
        f = np.asarray(base_shears_N, dtype=float)
        
        # Validar consistencia
        if len(d) != len(f):
            raise ValueError("Los vectores de desplazamientos y cortantes deben tener igual longitud")
        if len(d) < 3:
            raise ValueError("Se requieren al menos 3 puntos para bilinealizar")
            
        return _bilinearize_equal_energy(d, f)

    @staticmethod
    def run_n2_analysis(
        displacements_m: list[float],
        base_shears_N: list[float],
        mode_shape: list[float],
        masses_kg: list[float],
        Sa_spectrum_fn: Callable[[float], float],
        Tc_s: float,
    ) -> PushoverN2Result:
        """Ejecuta el análisis simplificado no lineal del método N2 (EC8)."""
        curve = CapacityCurve(
            displacements_m=tuple(displacements_m),
            base_shears_N=tuple(base_shears_N)
        )
        
        inp = PushoverN2Input(
            capacity_curve=curve,
            mode_shape=tuple(mode_shape),
            masses=tuple(masses_kg),
            Sa_spectrum=Sa_spectrum_fn,
            Tc=Tc_s
        )
        
        return analyze_pushover_n2(inp)
