"""
Espectros sísmicos de diseño — 5 códigos.

EU:  EN 1998-1 §3.2.2.2 / §3.2.2.5
AU:  AS 1170.4 §6.4
SG:  SS EN 1998-1 NA (idéntico EU con clases A-E suelo)
US:  ASCE 7-22 §11.4
CO:  NSR-10 §A.2.6
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


SpectrumCode = Literal["EU", "AU", "SG", "US", "CO"]


@dataclass(frozen=True)
class SpectrumInput:
    code: SpectrumCode
    ag_g: float                    # PGA (g)
    soil_class: str = "B"          # A-E (EU/SG/US) o Ae-Ee (AU) o A-E (CO)
    importance: float = 1.0
    R_or_q: float = 1.0            # R (US/CO) o q (EU/SG)
    Mw: float = 7.5                # AU usa M_w en spectrum hazard
    design_spectrum_ec8: bool = False
    beta_ec8: float = 0.20


def _eu_sg_spectrum(periods: np.ndarray, inp: SpectrumInput,
                      type1: bool = True) -> np.ndarray:
    """EN 1998-1 Type 1/2, Tabla 3.2/3.3 (§3.2.2.2 elástico o §3.2.2.5 diseño)."""
    params_t1 = {
        "A": (1.0, 0.15, 0.4, 2.0), "B": (1.2, 0.15, 0.5, 2.0),
        "C": (1.15, 0.20, 0.6, 2.0), "D": (1.35, 0.20, 0.8, 2.0),
        "E": (1.4, 0.15, 0.5, 2.0),
    }
    p = params_t1.get(inp.soil_class, params_t1["B"])
    S, TB, TC, TD = p
    ag = inp.ag_g * 9.80665 * inp.importance
    q = max(inp.R_or_q, 1.0)
    Sa = np.zeros_like(periods, dtype=float)
    if inp.design_spectrum_ec8:
        beta = inp.beta_ec8
        for i, T in enumerate(periods):
            if T < TB:
                Sa[i] = ag * S * (2.0 / 3.0 + (T / TB) * (2.5 / q - 2.0 / 3.0))
            elif T <= TC:
                Sa[i] = ag * S * 2.5 / q
            elif T <= TD:
                Sa[i] = max(ag * S * (2.5 / q) * (TC / T), beta * ag)
            else:
                Sa[i] = max(ag * S * (2.5 / q) * (TC * TD / (T * T)), beta * ag)
        return Sa

    for i, T in enumerate(periods):
        if T < TB:
            val = ag * S * (1.0 + (T / TB) * (1.5))
        elif T <= TC:
            val = ag * S * 2.5
        elif T <= TD:
            val = ag * S * 2.5 * (TC / T)
        else:
            val = ag * S * 2.5 * (TC * TD / (T * T))
        Sa[i] = val / inp.R_or_q
    return Sa


def _us_spectrum(periods: np.ndarray, inp: SpectrumInput) -> np.ndarray:
    """ASCE 7-22 §11.4 simplificado."""
    Ss_g = 1.5 * inp.ag_g
    S1_g = 0.6 * inp.ag_g
    Fa_table = {"A": 0.8, "B": 1.0, "C": 1.2, "D": 1.4, "E": 1.7}
    Fv_table = {"A": 0.8, "B": 1.0, "C": 1.5, "D": 1.9, "E": 2.4}
    Fa = Fa_table.get(inp.soil_class, 1.2)
    Fv = Fv_table.get(inp.soil_class, 1.5)
    SDS = (2/3) * Fa * Ss_g
    SD1 = (2/3) * Fv * S1_g
    Ts = SD1 / max(SDS, 1e-9)
    T0 = 0.2 * Ts
    Sa = np.zeros_like(periods, dtype=float)
    for i, T in enumerate(periods):
        if T <= T0 and T0 > 0:
            val = 0.4 * SDS + 0.6 * SDS * T / T0
        elif T <= Ts:
            val = SDS
        else:
            val = SD1 / T
        Sa[i] = val * 9.80665 / inp.R_or_q
    return Sa


def _au_spectrum(periods: np.ndarray, inp: SpectrumInput) -> np.ndarray:
    """AS 1170.4 §6.4 Tabla 6.4 — forma espectral Ch(T) continua en T = 0.1 s."""
    au_params = {
        "Ae": (0.8, 2.35, 0.30, 0.70),
        "Be": (1.0, 2.94, 0.30, 0.94),
        "Ce": (1.3, 3.68, 0.34, 1.25),
        "De": (1.1, 3.68, 0.54, 1.98),
        "Ee": (1.1, 3.68, 0.54, 1.98),
    }
    site_class = inp.soil_class if inp.soil_class in au_params else (
        {"A": "Ae", "B": "Be", "C": "Ce", "D": "De", "E": "Ee"}.get(inp.soil_class, "Be")
    )
    ch0, ch_p, t1, c1 = au_params[site_class]
    kp = 1.0
    Sa = np.zeros_like(periods, dtype=float)
    for i, T in enumerate(periods):
        if T <= 0.1:
            spectral = ch0 + (ch_p - ch0) * (T / 0.1)
        elif T <= t1:
            spectral = ch_p
        elif T <= 1.5:
            spectral = min(ch_p, c1 / max(T, 1e-9))
        else:
            spectral = 1.5 * c1 / max(T * T, 1e-9)
        Cs = kp * inp.ag_g * spectral * inp.importance
        Sa[i] = Cs * 9.80665 / inp.R_or_q
    return Sa


def _co_spectrum(periods: np.ndarray, inp: SpectrumInput) -> np.ndarray:
    """NSR-10 §A.2.6 — espectro de diseño Sa = α·Aa·Fa·I"""
    Fa_table = {"A": 0.8, "B": 1.0, "C": 1.2, "D": 1.5, "E": 1.7}
    Fv_table = {"A": 0.8, "B": 1.0, "C": 1.5, "D": 2.0, "E": 2.5}
    Fa = Fa_table.get(inp.soil_class, 1.2)
    Fv = Fv_table.get(inp.soil_class, 1.5)
    Aa = inp.ag_g
    Av = Aa
    SDS = 2.5 * Aa * Fa * inp.importance
    SD1 = 1.2 * Av * Fv * inp.importance
    Tc = SD1 / max(SDS, 1e-9)
    T0 = 0.2 * Tc
    TL = 4.0
    Sa = np.zeros_like(periods, dtype=float)
    for i, T in enumerate(periods):
        if T <= T0 and T0 > 0:
            val = SDS * (0.4 + 0.6 * T / T0)
        elif T <= Tc:
            val = SDS
        elif T <= TL:
            val = SD1 / T
        else:
            val = SD1 * TL / (T * T)
        Sa[i] = val * 9.80665 / inp.R_or_q
    return Sa


def multi_code_spectrum(periods: np.ndarray, inp: SpectrumInput) -> np.ndarray:
    periods = np.asarray(periods, dtype=float)
    if inp.code in ("EU", "SG"):
        return _eu_sg_spectrum(periods, inp)
    if inp.code == "US":
        return _us_spectrum(periods, inp)
    if inp.code == "AU":
        return _au_spectrum(periods, inp)
    if inp.code == "CO":
        return _co_spectrum(periods, inp)
    raise ValueError(f"Código '{inp.code}' no soportado")


__all__ = ["SpectrumCode", "SpectrumInput", "multi_code_spectrum"]
