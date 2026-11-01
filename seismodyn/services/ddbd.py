"""DDBD — Direct Displacement-Based Design (Priestley & Calvi, 2007).

Procedimiento de 6 pasos para edificios RC regulares:
  1. Perfil de desplazamiento target Δi(z) (drift limit + shape function).
  2. Sistema equivalente SDOF: Δd, Me, He.
  3. Amortiguamiento equivalente ξeq según ductilidad esperada.
  4. Espectro de desplazamiento reducido por ξeq.
  5. Período efectivo Te leyendo Δd en espectro.
  6. Cortante basal Vb = Ke·Δd y distribución a pisos.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("seismodyn.ddbd")


@dataclass(frozen=True)
class DDBDInput:
    """Datos de entrada DDBD para un edificio shear-type RC.

    Atributos:
        n_stories: número de pisos.
        masses: masa por piso (kg), bottom-up, len = n_stories.
        heights: altura acumulada al piso i (m), bottom-up.
        target_drift: deriva objetivo (e.g. 0.02 para 2%).
        mu_target: ductilidad target esperada (típico 2-4 RC).
        Sd_spectrum: callable T (s) → Sd (m) — espectro de desplazamiento (puede
            depender de ξeq via Eurocode reduction Eq. 3.5).
        building_type: 'frame' | 'wall' | 'dual' (controla shape function).
    """
    n_stories: int
    masses: tuple[float, ...]
    heights: tuple[float, ...]
    target_drift: float = 0.025
    mu_target: float = 3.0
    Sd_spectrum: object = None  # callable T -> Sd; si None usa EC8 default
    building_type: str = "frame"


@dataclass(frozen=True)
class DDBDResult:
    """Resultado del procedimiento DDBD."""
    delta_profile: tuple[float, ...]  # Δi(z)
    delta_d: float                    # desp. objetivo SDOF equivalente
    Me: float                         # masa efectiva
    He: float                         # altura efectiva
    xi_eq: float                      # amortiguamiento equivalente
    Te: float                         # período efectivo
    Ke: float                         # rigidez efectiva
    Vb: float                         # cortante basal
    Fi: tuple[float, ...]             # distribución de fuerzas por piso
    notes: list[str] = field(default_factory=list)


def _shape_function(z: np.ndarray, H: float, btype: str) -> np.ndarray:
    """Shape function δi/Δd según tipo de edificio (Priestley §6)."""
    if btype == "frame":
        n = len(z)
        if n <= 4:
            return z / H
        return (4 / 3) * (z / H) * (1 - z / (4 * H))
    elif btype == "wall":
        return (z / H) ** 2
    elif btype == "dual":
        return 0.5 * (z / H) + 0.5 * (z / H) ** 2
    else:
        return z / H


def _xi_eq_frame(mu: float, *, type_: str = "RC_frame") -> float:
    """Amortiguamiento equivalente Priestley Eq. 3.17a (RC frame)."""
    if type_ == "RC_frame":
        return 0.05 + 0.565 * (mu - 1) / (mu * np.pi)
    if type_ == "RC_wall":
        return 0.05 + 0.444 * (mu - 1) / (mu * np.pi)
    return 0.05


def _eta_damping(xi: float) -> float:
    """Factor de modificación espectral EC8 §3.2.2.2 Eq. 3.6."""
    return max(np.sqrt(10 / (5 + xi * 100)), 0.55)


def _default_ec8_displacement_spectrum(ag: float = 0.30, Tc: float = 0.6,
                                       TD: float = 2.0, xi: float = 0.05):
    """Espectro de desplazamiento EC8 con reducción por ξ."""
    eta = _eta_damping(xi)

    def Sd(T: float) -> float:
        T = max(T, 1e-6)
        if T <= Tc:
            return ag * 9.81 * (T / (2 * np.pi)) ** 2 * 2.5 * eta
        if T <= TD:
            return ag * 9.81 * (T / (2 * np.pi)) ** 2 * 2.5 * eta * (Tc / T)
        # T > T_D: S_e ∝ 1/T², luego S_d = S_e·(T/2π)² es CONSTANTE (meseta de
        # desplazamiento de EC8 entre T_D y T_E). Hasta 2026-11-01 se multiplicaba
        # por (T_D/2π)² en vez de (T/2π)² y S_d decaía como 1/T², de modo que la
        # búsqueda de T_e nunca podía pasar de T_D y el aviso «espectro no contiene
        # la demanda» saltaba con demandas que sí estaban en la meseta.
        return ag * 9.81 * (TD / (2 * np.pi)) ** 2 * 2.5 * eta * (Tc / TD)
    return Sd


def design_ddbd(inp: DDBDInput) -> DDBDResult:
    """Procedimiento DDBD completo."""
    if len(inp.masses) != inp.n_stories or len(inp.heights) != inp.n_stories:
        raise ValueError("len(masses) y len(heights) deben ser n_stories")
    if inp.target_drift <= 0 or inp.target_drift > 0.05:
        raise ValueError(f"target_drift fuera de rango razonable: {inp.target_drift}")
    if inp.mu_target < 1.0:
        raise ValueError(f"mu_target debe ser >= 1: {inp.mu_target}")
    notes: list[str] = []

    z = np.array(inp.heights)
    m = np.array(inp.masses)
    H = float(z[-1])

    # PASO 1: perfil Δi(z) — drift × shape
    delta_shape = _shape_function(z, H, inp.building_type)
    delta_top = inp.target_drift * H
    delta_profile = delta_top * delta_shape / delta_shape[-1]
    notes.append(
        f"Paso 1: Δtop = {delta_top*1000:.0f} mm, drift target = {inp.target_drift*100:.2f}%"
    )

    # PASO 2: SDOF equivalente
    sum_mDelta2 = float(np.sum(m * delta_profile ** 2))
    sum_mDelta = float(np.sum(m * delta_profile))
    sum_mDelta_z = float(np.sum(m * delta_profile * z))
    delta_d = sum_mDelta2 / sum_mDelta
    Me = sum_mDelta ** 2 / sum_mDelta2
    He = sum_mDelta_z / sum_mDelta
    notes.append(
        f"Paso 2: Δd = {delta_d*1000:.1f} mm, Me = {Me:.1f} kg, He = {He:.2f} m"
    )

    # PASO 3: amortiguamiento equivalente
    bt = "RC_frame" if inp.building_type == "frame" else "RC_wall"
    xi_eq = _xi_eq_frame(inp.mu_target, type_=bt)
    notes.append(f"Paso 3: ξeq = {xi_eq*100:.1f}% (μ = {inp.mu_target})")

    # PASO 4-5: espectro reducido + Te
    Sd = inp.Sd_spectrum or _default_ec8_displacement_spectrum(xi=xi_eq)
    T_search = np.linspace(0.1, 4.0, 4000)
    Sd_vals = np.array([Sd(T) for T in T_search])
    idx = int(np.argmin(np.abs(Sd_vals - delta_d)))
    Te = float(T_search[idx])
    if Sd_vals[-1] < delta_d:
        notes.append("AVISO: Sd(Tmax) < Δd; espectro no contiene la demanda objetivo")
    notes.append(f"Paso 4-5: Te = {Te:.3f} s (Sd[Te] = {Sd(Te)*1000:.1f} mm)")

    # PASO 6: Vb + distribución
    Ke = 4 * np.pi ** 2 * Me / Te ** 2
    Vb = Ke * delta_d
    sum_mD = float(np.sum(m * delta_profile))
    Fi = tuple(float(Vb * m[i] * delta_profile[i] / sum_mD) for i in range(inp.n_stories))
    notes.append(f"Paso 6: Vb = {Vb/1e3:.1f} kN, Ke = {Ke/1e6:.2f} MN/m")

    return DDBDResult(
        delta_profile=tuple(float(d) for d in delta_profile),
        delta_d=float(delta_d), Me=float(Me), He=float(He),
        xi_eq=float(xi_eq), Te=Te, Ke=float(Ke), Vb=float(Vb),
        Fi=Fi, notes=notes,
    )
