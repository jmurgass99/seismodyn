"""Estimación del período fundamental T1 por 3 métodos.

Adaptado de HW2 Problem 1 del estudiante UPC:
    1. GCM (Generalized Coordinate Method, Rayleigh quotient).
    2. Eigenvalue con sección agrietada (Icr = 0.5·Ig).
    3. EC8 empírico (Eq. 4.6): T1 = Ct·H^0.75.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("dynamicsjm.period_estimation")


@dataclass(frozen=True)
class PeriodEstimationInput:
    H_total: float                # altura total (m)
    n_stories: int
    masses: tuple[float, ...]      # kg, bottom-up
    heights: tuple[float, ...]     # m, bottom-up
    story_stiffness: tuple[float, ...]  # N/m por piso
    Ct_empirical: float = 0.075   # EC8 §4.3.3.2 Eq.4.6: RC frame = 0.075
    Icr_factor: float = 0.5       # 0.5 EC8 §4.3.1(7) cracked


@dataclass(frozen=True)
class PeriodEstimationResult:
    T_gcm: float                  # Rayleigh con Icr
    T_eigen: float                # Eigenvalue con Icr
    T_ec8: float                  # Empírico Ct·H^0.75
    T_recommended: float          # Adoptado para diseño
    notes: list[str]


def estimate_periods(inp: PeriodEstimationInput) -> PeriodEstimationResult:
    """Calcula los 3 métodos y recomienda T1."""
    m = np.array(inp.masses)
    k = np.array(inp.story_stiffness) * inp.Icr_factor

    n = inp.n_stories
    K = np.zeros((n, n))
    for i in range(n):
        K[i, i] = k[i] + (k[i + 1] if i < n - 1 else 0)
        if i < n - 1:
            K[i, i + 1] = -k[i + 1]
            K[i + 1, i] = -k[i + 1]
    M = np.diag(m)

    # Método 1: Rayleigh con shape lineal (GCM)
    z = np.array(inp.heights)
    shape = z / inp.H_total
    Mstar = float(shape @ M @ shape)
    Kstar = float(shape @ K @ shape)
    omega_gcm = np.sqrt(Kstar / Mstar) if Mstar > 0 else 0.0
    T_gcm = 2 * np.pi / omega_gcm if omega_gcm > 0 else 0.0

    # Método 2: Eigenvalue completo
    eigvals, _ = np.linalg.eig(np.linalg.inv(M) @ K)
    eigvals = np.real(eigvals)
    eigvals = eigvals[eigvals > 0]
    omega_eigen = np.sqrt(np.min(eigvals))
    T_eigen = 2 * np.pi / omega_eigen

    # Método 3: EC8 empírico
    T_ec8 = inp.Ct_empirical * (inp.H_total ** 0.75)

    T_recommended = T_eigen
    notes = [
        f"GCM Rayleigh (Icr·{inp.Icr_factor}): T = {T_gcm:.3f} s",
        f"Eigenvalue (Icr·{inp.Icr_factor}): T = {T_eigen:.3f} s",
        f"EC8 Eq.4.6 empírico (Ct={inp.Ct_empirical}): T = {T_ec8:.3f} s",
        f"Adoptado: T1 = {T_recommended:.3f} s (eigenvalue)",
    ]
    if abs(T_gcm - T_eigen) / T_eigen > 0.30:
        notes.append("AVISO: GCM y eigenvalue difieren >30%, revisar shape function")

    return PeriodEstimationResult(
        T_gcm=float(T_gcm), T_eigen=float(T_eigen), T_ec8=float(T_ec8),
        T_recommended=float(T_recommended), notes=notes,
    )
