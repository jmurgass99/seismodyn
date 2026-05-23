"""Pushover analysis — Método N2 (Fajfar, EC8-1 Annex B).

Procedimiento:
  1. Curva de capacidad MDOF (input externo, e.g. de SAP/ETABS o test).
  2. Conversión MDOF → SDOF equivalente (factor Γ).
  3. Bilinealización equal-energy → (Δy*, Fy*) y T*.
  4. Target displacement desde espectro elástico Sa-Sd (EC8 Annex B).
  5. Verificación capacidad/demanda.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

log = logging.getLogger("dynamicsjm.pushover")


@dataclass(frozen=True)
class CapacityCurve:
    """Curva pushover MDOF: desplazamiento de techo vs cortante basal."""
    displacements_m: tuple[float, ...]
    base_shears_N: tuple[float, ...]

    def __post_init__(self):
        if len(self.displacements_m) != len(self.base_shears_N):
            raise ValueError("displacements_m y base_shears_N deben tener misma longitud")
        if len(self.displacements_m) < 3:
            raise ValueError("curva con <3 puntos no es analizable")
        d = np.array(self.displacements_m)
        if np.any(np.diff(d) < 0):
            raise ValueError("displacements_m debe ser monótono creciente")


@dataclass(frozen=True)
class PushoverN2Input:
    """Inputs para análisis N2 (EC8 Annex B)."""
    capacity_curve: CapacityCurve
    mode_shape: tuple[float, ...]      # φ normalizado a φ_top = 1
    masses: tuple[float, ...]          # kg por piso (bottom-up, len = N)
    Sa_spectrum: Callable[[float], float]  # T (s) -> Sa elástico (m/s²)
    Tc: float                           # período de esquina del espectro (s)
    damping: float = 0.05


@dataclass(frozen=True)
class BilinearSDOF:
    """Sistema SDOF bilineal equivalente."""
    Dy_star: float       # m, desplazamiento de fluencia SDOF
    Fy_star: float       # N, cortante de fluencia SDOF
    T_star: float        # s, período elástico SDOF
    m_star: float        # kg, masa SDOF
    k_star: float        # N/m, rigidez SDOF
    Gamma: float         # factor de participación
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PushoverN2Result:
    """Resultado del análisis N2."""
    sdof: BilinearSDOF
    d_et_star: float     # desp. elástico SDOF del espectro
    d_t_star: float      # target displacement SDOF
    d_t: float           # target displacement MDOF (= Γ·d_t*)
    q_u: float           # ductilidad demanda
    is_short_period: bool  # T* < Tc
    capacity_OK: bool    # d_t ≤ d_capacity
    d_capacity: float    # último desp. de la curva
    notes: list[str] = field(default_factory=list)


def _convert_mdof_to_sdof(curve: CapacityCurve, phi: np.ndarray,
                            masses: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Conversión EC8 Annex B Eq. B.1-B.4: D* = D_top/Γ, F* = V/Γ."""
    m_phi = masses * phi
    m_phi2 = masses * phi ** 2
    Gamma = float(np.sum(m_phi) / np.sum(m_phi2))
    m_star = float(np.sum(m_phi))
    D = np.array(curve.displacements_m) / Gamma
    F = np.array(curve.base_shears_N) / Gamma
    return D, F, Gamma, m_star


def _bilinearize_equal_energy(D: np.ndarray, F: np.ndarray) -> tuple[float, float, float]:
    """Bilinealización equal-energy EC8 Annex B Eq. B.6.

    Asume:
      - Fy* = F* en el último punto (cuando la curva ya plastificó).
      - Dy* tal que área bajo la real = área bilineal idealizada.

    Returns (Dy_star, Fy_star, k_star).
    """
    Fu = float(F[-1])
    Du = float(D[-1])
    # Área real bajo la curva (trapecio)
    # np.trapezoid (NumPy 2+) con fallback a np.trapz para versiones legacy
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    A_real = float(_trapz(F, D))
    # Equal energy: A_real = Fu * (Du - Dy/2)
    # => Dy = 2 * (Du - A_real / Fu)
    Dy = 2.0 * (Du - A_real / Fu)
    if Dy <= 0 or Dy > Du:
        # Fallback: keep it strictly inside bounds to maximize energy equivalence
        Dy = max(0.01 * Du, min(0.99 * Du, Dy))
    k = Fu / Dy
    return float(Dy), float(Fu), float(k)


def _target_displacement_ec8(d_et_star: float, T_star: float, Tc: float,
                                Fy_star: float, m_star: float,
                                Sa_at_T_star: float) -> tuple[float, float, bool]:
    """Target displacement EC8 Annex B §B.5.

    Returns (d_t_star, q_u, is_short_period).
    """
    # q_u = ratio of demand elastic / yield capacity
    q_u = Sa_at_T_star * m_star / Fy_star

    if T_star >= Tc:
        # Long period: equal displacement
        d_t_star = d_et_star
        short = False
    else:
        # Short period: correction Eq. B.7
        if q_u <= 1.0:
            d_t_star = d_et_star
        else:
            d_t_star = (d_et_star / q_u) * (1.0 + (q_u - 1.0) * Tc / T_star)
            d_t_star = max(d_t_star, d_et_star)
        short = True
    return float(d_t_star), float(q_u), short


def analyze_pushover_n2(inp: PushoverN2Input) -> PushoverN2Result:
    """Análisis N2 completo."""
    phi = np.array(inp.mode_shape)
    masses = np.array(inp.masses)
    if len(phi) != len(masses):
        raise ValueError("mode_shape y masses deben tener misma longitud")
    if abs(phi[-1] - 1.0) > 1e-6:
        log.warning("mode_shape no está normalizado a φ_top=1 (φ_top=%.3f)", phi[-1])

    # PASO 1: MDOF → SDOF
    D, F, Gamma, m_star = _convert_mdof_to_sdof(inp.capacity_curve, phi, masses)

    # PASO 2: Bilinealización
    Dy_star, Fy_star, k_star = _bilinearize_equal_energy(D, F)
    T_star = 2 * np.pi * np.sqrt(m_star / k_star)

    sdof = BilinearSDOF(
        Dy_star=Dy_star, Fy_star=Fy_star, T_star=T_star,
        m_star=m_star, k_star=k_star, Gamma=Gamma,
        notes=[
            f"Γ = {Gamma:.3f}",
            f"m* = {m_star/1e3:.1f} t",
            f"T* = {T_star:.3f} s",
            f"Dy* = {Dy_star*1000:.1f} mm, Fy* = {Fy_star/1e3:.1f} kN",
        ],
    )

    # PASO 3: target displacement
    Sa = float(inp.Sa_spectrum(T_star))
    d_et_star = Sa * (T_star / (2 * np.pi)) ** 2
    d_t_star, q_u, short = _target_displacement_ec8(
        d_et_star, T_star, inp.Tc, Fy_star, m_star, Sa,
    )
    d_t = Gamma * d_t_star

    d_capacity = float(inp.capacity_curve.displacements_m[-1])
    capacity_OK = d_t <= d_capacity

    notes = [
        f"Sa(T*={T_star:.3f}s) = {Sa:.3f} m/s²",
        f"d_et* = {d_et_star*1000:.1f} mm",
        f"q_u = {q_u:.2f} (short period = {short})",
        f"d_t* = {d_t_star*1000:.1f} mm, d_t = Γ·d_t* = {d_t*1000:.1f} mm",
        f"Capacidad última = {d_capacity*1000:.1f} mm → {'OK' if capacity_OK else 'INSUFICIENTE'}",
    ]

    return PushoverN2Result(
        sdof=sdof, d_et_star=d_et_star, d_t_star=d_t_star, d_t=d_t,
        q_u=q_u, is_short_period=short,
        capacity_OK=capacity_OK, d_capacity=d_capacity, notes=notes,
    )
