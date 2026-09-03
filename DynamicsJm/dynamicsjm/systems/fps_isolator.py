"""
Friction Pendulum System (FPS) — aislador de fricción pendular.

Modelo bilineal:
    K_eff = W·(1/R + μ/D)
    T_eff = 2π·√(W/(g·K_eff))
    F = (W/R)·D + μ·W·sign(v)
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi, sqrt
from typing import Any

GRAVITY = 9.80665


@dataclass(frozen=True)
class FPSInput:
    W_kN: float                  # peso vertical
    radius_curvature_m: float
    mu_friction: float = 0.05
    design_displacement_m: float = 0.20


VALIDATION_LEVEL = "experimental"


@dataclass(frozen=True)
class FPSResult:
    K_eff_kN_per_m: float
    T_eff_s: float
    yield_force_kN: float
    damping_eff: float            # ξ_eff por método ASCE 7-22 §17.2.8
    validation_level: str = "experimental"

    def to_dict(self) -> dict[str, Any]:
        return {
            "K_eff_kN_per_m": self.K_eff_kN_per_m,
            "T_eff_s": self.T_eff_s,
            "yield_force_kN": self.yield_force_kN,
            "damping_eff": self.damping_eff,
            "validation_level": self.validation_level,
        }


def evaluate_fps(inp: FPSInput) -> FPSResult:
    """[ESTADO: EXPERIMENTAL] Aisladores de péndulo de fricción FPS (ASCE 7-22 §17.2.8)."""
    if inp.W_kN <= 0 or inp.radius_curvature_m <= 0:
        raise ValueError("W y R deben ser > 0")
    W = inp.W_kN
    R = inp.radius_curvature_m
    mu = inp.mu_friction
    D = inp.design_displacement_m

    K_eff = W * (1.0 / R + mu / D)
    M = W / GRAVITY
    T_eff = 2 * pi * sqrt(M / K_eff)
    Fy = mu * W
    # Damping equiv (ASCE 7-22 §17.2.8.1)
    beta = (2.0 / pi) * (mu / (mu + D / R))

    return FPSResult(K_eff_kN_per_m=K_eff, T_eff_s=T_eff,
                      yield_force_kN=Fy, damping_eff=beta)


__all__ = ["FPSInput", "FPSResult", "evaluate_fps"]
