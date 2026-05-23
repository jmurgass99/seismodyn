"""
Fourier series decomposition of periodic forcing functions and SDOF response
through harmonic superposition.

References: UPC `fourier_series.py`, Problems PDF Ex.10 (aerobics/dance pulse).
"""
from __future__ import annotations
import numpy as np
import scipy.integrate as spi
from typing import Tuple


class FourierSeries:
    @staticmethod
    def decompose(F: np.ndarray, t: np.ndarray, n_terms: int = 6,
                  period: float = None) -> Tuple[float, np.ndarray, np.ndarray, float]:
        """
        Decompose a sampled periodic signal F(t) into:
            F(t) ~ a0/2 + sum_n [ a_n cos(n Omega t) + b_n sin(n Omega t) ]

        Returns
        -------
        a0, a_n (array), b_n (array), Omega
        """
        if period is None:
            period = t[-1] - t[0]
        Omega = 2 * np.pi / period
        # Divide by the integration window so the formula is consistent over
        # any integer number of periods (matches UPC convention).
        window = t[-1] - t[0]
        a0 = (2.0 / window) * spi.trapezoid(F, t)
        a_n = np.zeros(n_terms)
        b_n = np.zeros(n_terms)
        for i in range(1, n_terms + 1):
            a_n[i - 1] = (2.0 / window) * spi.trapezoid(F * np.cos(i * Omega * t), t)
            b_n[i - 1] = (2.0 / window) * spi.trapezoid(F * np.sin(i * Omega * t), t)
        return a0, a_n, b_n, Omega

    @staticmethod
    def reconstruct(a0: float, a_n: np.ndarray, b_n: np.ndarray,
                    Omega: float, t: np.ndarray) -> np.ndarray:
        F = np.full_like(t, a0 / 2.0)
        for i in range(len(a_n)):
            n = i + 1
            F += a_n[i] * np.cos(n * Omega * t) + b_n[i] * np.sin(n * Omega * t)
        return F

    @staticmethod
    def harmonics_amplitude_phase(a_n: np.ndarray, b_n: np.ndarray
                                  ) -> Tuple[np.ndarray, np.ndarray]:
        """Combine a_n cos + b_n sin into F_n * sin(n Omega t + phi_n)."""
        F_n = np.sqrt(a_n ** 2 + b_n ** 2)
        phi_n = np.arctan2(a_n, b_n)
        return F_n, phi_n


class HarmonicSDOFResponse:
    """
    Steady-state SDOF response to a Fourier-decomposed periodic force, using
    the closed-form dynamic magnification factor for each harmonic.

        u_steady(t) = F0/k + sum_n F_n/k * H_n * sin(n*Omega*t + phi_n - dphi_n)
    """

    @staticmethod
    def steady_state(system, t: np.ndarray, a0: float, a_n: np.ndarray,
                     b_n: np.ndarray, Omega: float) -> np.ndarray:
        k = system.stiffness
        wn = system.omega_n
        zeta = system.damping_ratio

        F_n, phi_n = FourierSeries.harmonics_amplitude_phase(a_n, b_n)
        u = np.full_like(t, (a0 / 2.0) / k)  # static contribution
        for i in range(len(F_n)):
            n = i + 1
            gamma = (n * Omega) / wn
            H = 1.0 / np.sqrt((1 - gamma ** 2) ** 2 + (2 * zeta * gamma) ** 2)
            dphi = np.arctan2(2 * zeta * gamma, 1 - gamma ** 2)
            u += (F_n[i] / k) * H * np.sin(n * Omega * t + phi_n[i] - dphi)
        return u

    @staticmethod
    def magnification_per_harmonic(system, n_harmonics: int, Omega: float
                                   ) -> np.ndarray:
        wn = system.omega_n
        zeta = system.damping_ratio
        H = np.zeros(n_harmonics)
        for i in range(n_harmonics):
            n = i + 1
            gamma = (n * Omega) / wn
            H[i] = 1.0 / np.sqrt((1 - gamma ** 2) ** 2 + (2 * zeta * gamma) ** 2)
        return H


class WalkingPulse:
    """
    Half-sine walking/jumping pulse used in UPC Ex.10 (aerobics).
    Pulse acts during a fraction `contact_ratio` of each period, zero otherwise.
    """

    def __init__(self, weight: float, frequency: float, contact_ratio: float = 0.5):
        self.weight = float(weight)
        self.frequency = float(frequency)
        self.contact_ratio = float(contact_ratio)

    def __call__(self, t):
        Tf = 1.0 / self.frequency
        c  = self.contact_ratio
        ts = np.atleast_1d(t).astype(float)
        out = np.zeros_like(ts)
        mask = (ts % Tf) < (c * Tf)
        out[mask] = (np.pi / 2 / c) * np.sin(np.pi * (ts[mask] % Tf) / (c * Tf))
        out *= self.weight
        return out if out.size != 1 else float(out[0])
