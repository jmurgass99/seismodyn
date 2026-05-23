"""Servicios PBEE: fragility, pérdida financiera."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FragilityInput:
    """Parámetros de una curva de fragilidad lognormal."""
    median_intensity: float    # IM media (g, m/s, etc.)
    beta: float                # dispersión lognormal
    intensities: list[float]   # eje de evaluación


@dataclass(frozen=True)
class FragilityCurve:
    intensities: list[float]
    probabilities: list[float]


def lognormal_fragility(inp: FragilityInput) -> FragilityCurve:
    """Evalúa P(DS >= ds | IM) = Phi(ln(IM/IM_median)/beta)."""
    from scipy.stats import norm
    intens = np.array(inp.intensities)
    probs = norm.cdf(np.log(intens / inp.median_intensity) / inp.beta)
    return FragilityCurve(intensities=intens.tolist(),
                            probabilities=probs.tolist())
