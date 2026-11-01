"""
Tuned Liquid Damper (TLD) — diseño para suprimir resonancia en torres.

Modelo Sun-Fujino (1989/1992) — tanque rectangular con líquido.

f_TLD = (1/2π)·√(g/L · tanh(π·h/L))

donde L es la longitud del tanque y h la altura del líquido.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt, tanh


@dataclass(frozen=True)
class TLDInput:
    f_target_Hz: float                # frecuencia objetivo (≈ f_estructura)
    tank_length_m: float = 1.0
    mass_ratio: float = 0.02          # μ = m_L / M_main
    M_main_kg: float = 100_000.0


@dataclass(frozen=True)
class TLDResult:
    liquid_depth_m: float
    liquid_mass_kg: float
    tank_length_m: float
    f_TLD_Hz: float
    damping_eff: float


GRAVITY = 9.80665


def design_tld(inp: TLDInput) -> TLDResult:
    """Encuentra la profundidad de líquido h para sintonizar f_TLD."""
    L = inp.tank_length_m
    f = inp.f_target_Hz
    # f² = (g/L · tanh(πh/L)) / (4π²) → π·h/L = atanh(...)
    target = (2 * pi * f) ** 2 * L / GRAVITY
    if target >= 1.0:
        # La frecuencia de oleaje tiene techo en aguas profundas: f_max = (1/2π)·√(g/L).
        # Hasta 2026-11-01 se «saturaba» a h = 5·L y se devolvía f_TLD = f_target como
        # si se hubiera alcanzado: un tanque imposible con etiqueta de sintonizado.
        f_max = sqrt(GRAVITY / L) / (2 * pi)
        raise ValueError(
            f"f_target = {f:.3f} Hz no es alcanzable con L = {L:.2f} m: el techo de "
            f"aguas profundas es f_max = (1/2π)·√(g/L) = {f_max:.3f} Hz. Reduce L "
            f"(L < g/(2π·f)² = {GRAVITY / (2 * pi * f) ** 2:.2f} m)."
        )
    import math
    x = 0.5 * math.log((1 + target) / (1 - target))
    h = x * L / pi
    f_tld = sqrt(GRAVITY / L * tanh(pi * h / L)) / (2 * pi)
    # Masa líquido
    rho_water = 1000.0
    m_L = inp.mass_ratio * inp.M_main_kg
    width = m_L / (rho_water * L * h) if h > 0 else 0.0

    # Damping efectivo Sun-Fujino: ξ_TLD ≈ 0.5·√(ν/(π·f·L²))
    # Para agua ν ≈ 1e-6 m²/s → ξ_TLD muy bajo, real necesita screens
    xi = 0.05  # típico con damping screens

    return TLDResult(
        liquid_depth_m=h, liquid_mass_kg=m_L,
        tank_length_m=L, f_TLD_Hz=f_tld, damping_eff=xi,
    )


__all__ = ["TLDInput", "TLDResult", "design_tld", "GRAVITY"]
