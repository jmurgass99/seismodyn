"""dynamicsjm.stick_models
=========================
Modelo de masas concentradas (stick model) para edificios de cortante MDOF.
Consolidado desde StickModelsJm.
"""
from __future__ import annotations
import math
from typing import Sequence


def shear_building_periods(masses: Sequence[float], stiffs: Sequence[float]) -> list[float]:
    """Períodos naturales (s) del edificio de cortante ordenados de mayor a menor."""
    import numpy as np
    from scipy.linalg import eigh

    n = len(masses)
    M = np.diag(np.asarray(masses, dtype=float))
    K = np.zeros((n, n), dtype=float)
    k = np.asarray(stiffs, dtype=float)

    for i in range(n):
        K[i, i] += k[i]
        if i > 0:
            K[i - 1, i - 1] += k[i]
            K[i, i - 1] -= k[i]
            K[i - 1, i] -= k[i]

    w2 = eigh(K, M, eigvals_only=True)
    w2 = np.clip(w2, a_min=1e-30, a_max=None)
    w = np.sqrt(w2)
    periods = 2.0 * math.pi / w
    periods = np.sort(periods)[::-1]
    return [float(p) for p in periods]


def generate_opensees_stick_script(heights: Sequence[float], masses: Sequence[float], stiffs: Sequence[float]) -> str:
    """Genera el script OpenSeesPy del stick model."""
    lines = [
        '"""Stick model generado por DynamicsJm (OpenSeesPy)."""',
        'import openseespy.opensees as ops',
        '',
        'ops.wipe()',
        "ops.model('basic', '-ndm', 1, '-ndf', 1)",
    ]
    return "\n".join(lines)


__all__ = ["shear_building_periods", "generate_opensees_stick_script"]
