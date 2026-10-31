"""
Frequency-sweep utilities for harmonic excitation of SDOF systems.

References: UPC `frequency_sweep.py`, Problems PDF Ex.5.
"""
from __future__ import annotations
import numpy as np
from typing import Tuple


class FrequencySweep:
    @staticmethod
    def displacement_factor(gamma: np.ndarray, zeta: float) -> np.ndarray:
        """
        H_u(gamma, zeta) = 1 / sqrt( (1-gamma^2)^2 + (2 zeta gamma)^2 )
        gamma = Omega / omega_n
        """
        gamma = np.asarray(gamma, dtype=float)
        return 1.0 / np.sqrt((1 - gamma ** 2) ** 2 + (2 * zeta * gamma) ** 2)

    @staticmethod
    def acceleration_factor(gamma: np.ndarray, zeta: float) -> np.ndarray:
        """
        H_a = gamma^2 / sqrt( (1-gamma^2)^2 + (2 zeta gamma)^2 )
        """
        gamma = np.asarray(gamma, dtype=float)
        return gamma ** 2 / np.sqrt((1 - gamma ** 2) ** 2 + (2 * zeta * gamma) ** 2)

    @staticmethod
    def transmissibility(gamma: np.ndarray, zeta: float) -> np.ndarray:
        """
        TR(gamma, zeta) = sqrt( 1 + (2 zeta gamma)^2 ) / sqrt( (1-gamma^2)^2 + (2 zeta gamma)^2 )
        Ratio of force/displacement transmitted to support.
        """
        gamma = np.asarray(gamma, dtype=float)
        return (np.sqrt(1 + (2 * zeta * gamma) ** 2) /
                np.sqrt((1 - gamma ** 2) ** 2 + (2 * zeta * gamma) ** 2))

    @staticmethod
    def sweep(zeta_values, gamma_range=(0.0, 3.0), n: int = 200
              ) -> Tuple[np.ndarray, dict]:
        """
        Return gamma grid + dict {zeta: (H_u, H_a, TR)} for each damping value.
        """
        gamma = np.linspace(gamma_range[0], gamma_range[1], n)
        out = {}
        for z in zeta_values:
            out[float(z)] = (FrequencySweep.displacement_factor(gamma, z),
                             FrequencySweep.acceleration_factor(gamma, z),
                             FrequencySweep.transmissibility(gamma, z))
        return gamma, out

    @staticmethod
    def resonance_amplification(zeta: float) -> float:
        """Peak displacement DAF at resonance (gamma=1): H = 1/(2 zeta)."""
        if zeta <= 0:
            return np.inf
        return 1.0 / (2.0 * zeta)
