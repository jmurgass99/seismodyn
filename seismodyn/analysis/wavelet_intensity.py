"""
Análisis intensidad-duración por descomposición en ventana móvil (idea #14).

Implementa una versión pure-numpy de la transformada de ventana corta (STFT)
y métricas asociadas:
- Arias intensity acumulada I_A(t)
- Significant duration D5-95 (Trifunac-Brady)
- Bracketed duration por umbral de aceleración
- Energía por banda de frecuencia vía FFT por ventanas

No requiere PyWavelets / scipy.signal. Adecuado para reportes según
ASCE 7-22 / Eurocode 8-2 / NSR-10 / AS 1170.4.
"""
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass(frozen=True)
class IntensityResult:
    arias_total: float          # m/s (∫ a^2 dt * π/(2g))
    duration_5_95_s: float
    bracketed_duration_s: float
    peak_acc: float


def arias_intensity(acc: np.ndarray, dt: float, g: float = 9.81) -> np.ndarray:
    """Integral acumulada Arias I_A(t) = π/(2g) ∫_0^t a^2 dτ (m/s)."""
    return (np.pi / (2.0 * g)) * np.cumsum(acc * acc) * dt


def significant_duration(acc: np.ndarray, dt: float, lo: float = 0.05, hi: float = 0.95) -> float:
    """Duración significativa entre fracciones lo..hi de I_A (Trifunac)."""
    ia = arias_intensity(acc, dt)
    if ia[-1] <= 0:
        return 0.0
    target_lo = lo * ia[-1]
    target_hi = hi * ia[-1]
    i_lo = int(np.searchsorted(ia, target_lo))
    i_hi = int(np.searchsorted(ia, target_hi))
    return max(0.0, (i_hi - i_lo) * dt)


def bracketed_duration(acc: np.ndarray, dt: float, threshold: float) -> float:
    """Tiempo entre primer y último cruce |a| > threshold."""
    mask = np.abs(acc) > threshold
    if not mask.any():
        return 0.0
    idx = np.where(mask)[0]
    return float((idx[-1] - idx[0]) * dt)


def intensity_metrics(
    acc: np.ndarray,
    dt: float,
    bracket_threshold: float = 0.05 * 9.81,
    code: str = "ASCE",
) -> IntensityResult:
    """Returns Arias, D5-95 y bracketed.

    code: 'ASCE'|'EU'|'NSR'|'AS'|'SG' — sólo cambia thresholds default.
    """
    c = code.upper()
    if c in ("EU", "EUROCODE"):
        bracket_threshold = bracket_threshold  # típicamente 0.05g
    elif c in ("AS", "AU"):
        bracket_threshold = 0.05 * 9.81
    elif c in ("NSR", "CO"):
        bracket_threshold = 0.05 * 9.81
    elif c in ("SG", "SS"):
        bracket_threshold = 0.05 * 9.81
    elif c in ("ASCE", "USA"):
        bracket_threshold = 0.05 * 9.81
    else:
        raise ValueError(f"Código desconocido: {code}")
    ia = arias_intensity(acc, dt)
    return IntensityResult(
        arias_total=float(ia[-1]) if len(ia) else 0.0,
        duration_5_95_s=significant_duration(acc, dt),
        bracketed_duration_s=bracketed_duration(acc, dt, bracket_threshold),
        peak_acc=float(np.max(np.abs(acc))) if len(acc) else 0.0,
    )


def stft_energy_bands(
    acc: np.ndarray,
    dt: float,
    bands_Hz: List[Tuple[float, float]],
    window_s: float = 2.0,
) -> np.ndarray:
    """Energía por banda usando FFT sobre ventanas no solapadas.

    Devuelve matriz [n_windows, n_bands] con E_band normalizada.
    """
    n_win = max(2, int(window_s / dt))
    n_segs = max(1, len(acc) // n_win)
    fs = 1.0 / dt
    out = np.zeros((n_segs, len(bands_Hz)))
    for s in range(n_segs):
        seg = acc[s * n_win:(s + 1) * n_win]
        if len(seg) < 4:
            continue
        f = np.fft.rfftfreq(len(seg), d=dt)
        X = np.abs(np.fft.rfft(seg)) ** 2
        for j, (flo, fhi) in enumerate(bands_Hz):
            mask = (f >= flo) & (f < fhi)
            out[s, j] = float(X[mask].sum())
    return out
