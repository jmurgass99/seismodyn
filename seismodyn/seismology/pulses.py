"""
Canonical force-pulse generators and shock spectrum (Chopra Ch.4).
Useful for blast, hammer, vehicle-impact and ramp loadings.

All pulses are scalar functions F(t) returning 0 outside their active window
[0, t_d]. Shock spectrum returns u_max * (omega^2) / a_max for varying t_d/T.
"""
from __future__ import annotations
import numpy as np
from typing import Callable

from ..systems.sdof import SDOFSystem
from ..solvers.direct import DirectSolver


class Pulse:
    @staticmethod
    def rectangular(F0: float, t_d: float) -> Callable[[np.ndarray], np.ndarray]:
        def f(t):
            t = np.asarray(t, dtype=float)
            return np.where((t >= 0) & (t <= t_d), F0, 0.0)
        return f

    @staticmethod
    def half_sine(F0: float, t_d: float) -> Callable[[np.ndarray], np.ndarray]:
        def f(t):
            t = np.asarray(t, dtype=float)
            return np.where((t >= 0) & (t <= t_d),
                            F0 * np.sin(np.pi * t / t_d), 0.0)
        return f

    @staticmethod
    def triangular(F0: float, t_d: float) -> Callable[[np.ndarray], np.ndarray]:
        """Symmetric triangle, peak at t_d/2."""
        def f(t):
            t = np.asarray(t, dtype=float)
            rising  = (t >= 0) & (t <= t_d / 2)
            falling = (t > t_d / 2) & (t <= t_d)
            out = np.zeros_like(t)
            out[rising]  = 2 * F0 * t[rising] / t_d
            out[falling] = 2 * F0 * (1 - t[falling] / t_d)
            return out
        return f

    @staticmethod
    def ramp(F0: float, t_r: float) -> Callable[[np.ndarray], np.ndarray]:
        """Linear ramp to F0 in time t_r, then constant."""
        def f(t):
            t = np.asarray(t, dtype=float)
            ramping = (t >= 0) & (t < t_r)
            held    = t >= t_r
            out = np.zeros_like(t)
            out[ramping] = F0 * t[ramping] / t_r
            out[held]    = F0
            return out
        return f

    @staticmethod
    def step_with_ramp(F0: float, t_r: float, t_hold: float) -> Callable:
        """Ramp up in t_r, hold for t_hold, then drop to zero."""
        def f(t):
            t = np.asarray(t, dtype=float)
            out = np.zeros_like(t)
            up   = (t >= 0) & (t < t_r)
            flat = (t >= t_r) & (t <= t_r + t_hold)
            out[up]   = F0 * t[up] / t_r
            out[flat] = F0
            return out
        return f

    @staticmethod
    def impulse(F0: float, dt: float) -> Callable[[np.ndarray], np.ndarray]:
        """Dirac-like impulse of magnitude F0 over single step dt (area = F0*dt)."""
        def f(t):
            t = np.asarray(t, dtype=float)
            return np.where((t >= 0) & (t < dt), F0, 0.0)
        return f


class ShockSpectrum:
    """
    Shock spectrum: peak normalised displacement vs the ratio t_d/T,
    for a given pulse shape. The result is dimensionless if you divide
    by the static displacement F0/k.
    """

    @staticmethod
    def compute(pulse_factory: Callable[[float, float], Callable],
                F0: float, t_d_values: np.ndarray,
                T_struct: float = 1.0,
                damping: float = 0.0,
                t_tail_factor: float = 4.0,
                samples_per_period: int = 200) -> np.ndarray:
        """
        For each t_d in t_d_values, build pulse_factory(F0, t_d), solve a SDOF
        with the given period and damping, and record max|u|*k/F0.
        Returns normalised displacement spectrum (dimensionless).
        """
        omega = 2 * np.pi / T_struct
        m = 1.0
        k = m * omega ** 2
        sdof = SDOFSystem(mass=m, stiffness=k, damping_ratio=damping)
        peaks = np.zeros_like(t_d_values, dtype=float)
        for i, t_d in enumerate(t_d_values):
            t_end = max(t_d, T_struct) * t_tail_factor
            n = int(samples_per_period * (t_end / T_struct))
            t = np.linspace(0, t_end, max(n, 200))
            F = pulse_factory(F0, t_d)(t)
            u, _, _ = DirectSolver.newmark_beta(sdof, t, F)
            peaks[i] = np.max(np.abs(u)) * k / F0
        return peaks
