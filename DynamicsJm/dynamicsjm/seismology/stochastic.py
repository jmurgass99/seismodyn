"""
Generación estocástica de acelerogramas — Boore (2003) point-source
stochastic + envolvente Saragoni-Hart (1973) para análisis preliminar
cuando no hay registros disponibles.

Producto: acelerograma artificial compatible con el espectro objetivo
en frecuencia, útil para ejercitar `solvers/zoh.py` + `analysis/ida.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class StochasticInput:
    duration_s: float = 20.0
    dt_s: float = 0.01
    Mw: float = 6.5            # momento sísmico (magnitud)
    R_km: float = 30.0         # distancia hipocentral
    Vs30_m_s: float = 760.0    # velocidad de corte promedio 30 m
    PGA_target_g: float | None = None  # si se da, escala al objetivo
    seed: int | None = None


def _saragoni_hart_envelope(t: np.ndarray, t_d: float,
                              t_rise: float = 1.5,
                              t_decay: float = 8.0) -> np.ndarray:
    """Envolvente Saragoni-Hart (1973)."""
    A = (t / t_rise) ** 2
    decay = np.exp(-(t - t_rise) / t_decay)
    env = np.where(t < t_rise, A, np.where(t < t_d, decay, decay * 0.1))
    return env / max(env.max(), 1e-9)


def _boore_atkinson_spectrum(f: np.ndarray, Mw: float, R: float,
                                Vs30: float) -> np.ndarray:
    """Espectro source-path-site simplificado (Boore-Atkinson 2008)."""
    # Source: Brune omega² model
    M0 = 10 ** (1.5 * Mw + 16.05)  # dyne·cm → N·m
    delta_sigma_bars = 100.0
    fc = 4.9e6 * 3.5 * (delta_sigma_bars / M0) ** (1 / 3)
    fc = max(fc, 0.05)
    source = M0 * (2 * np.pi * f) ** 2 / (1 + (f / fc) ** 2)

    # Path: 1/R + Q anelastic attenuation
    Q = 180 * f ** 0.45
    path = (1.0 / max(R, 1.0)) * np.exp(-np.pi * f * R / (Q * 3.5))

    # Site: kappa simple
    kappa = 0.04
    site = np.exp(-np.pi * kappa * f)

    return source * path * site


def generate_stochastic_accelerogram(inp: StochasticInput) -> np.ndarray:
    """Acelerograma artificial (m/s²) con envelope Saragoni-Hart
    y espectro Boore-Atkinson."""
    rng = np.random.default_rng(inp.seed)
    n = int(inp.duration_s / inp.dt_s)
    t = np.arange(n) * inp.dt_s

    # Ruido blanco gaussiano
    white = rng.standard_normal(n)

    # Aplicar envelope
    env = _saragoni_hart_envelope(t, t_d=inp.duration_s * 0.8)
    windowed = white * env

    # FFT, filtrar por espectro Boore-Atkinson
    fft = np.fft.rfft(windowed)
    freqs = np.fft.rfftfreq(n, inp.dt_s)
    spec = _boore_atkinson_spectrum(np.maximum(freqs, 0.01), inp.Mw,
                                      inp.R_km, inp.Vs30_m_s)
    filt = fft * spec / np.maximum(np.abs(fft).mean(), 1e-9)
    accel = np.fft.irfft(filt, n=n)

    # Escalar a PGA objetivo si se proporciona
    if inp.PGA_target_g is not None:
        scale = inp.PGA_target_g * 9.80665 / max(np.max(np.abs(accel)), 1e-9)
        accel = accel * scale

    return accel.astype(float)


__all__ = ["StochasticInput", "generate_stochastic_accelerogram"]
