"""
Espectros sísmicos de diseño — 5 códigos.

EU:  EN 1998-1 §3.2.2.2
AU:  AS 1170.4 §6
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
    soil_class: str = "B"          # A-E (EU/SG/US) o Ce-Ee (AU) o A-E (CO)
    importance: float = 1.0
    R_or_q: float = 1.0            # R (US/CO) o q (EU/SG)
    Mw: float = 7.5                # AU usa M_w en spectrum hazard


def _eu_sg_spectrum(periods: np.ndarray, inp: SpectrumInput,
                      type1: bool = True) -> np.ndarray:
    """EN 1998-1 Type 1/2, Tabla 3.2/3.3."""
    params_t1 = {
        "A": (1.0, 0.15, 0.4, 2.0), "B": (1.2, 0.15, 0.5, 2.0),
        "C": (1.15, 0.20, 0.6, 2.0), "D": (1.35, 0.20, 0.8, 2.0),
        "E": (1.4, 0.15, 0.5, 2.0),
    }
    p = params_t1.get(inp.soil_class, params_t1["B"])
    S, TB, TC, TD = p
    ag = inp.ag_g * 9.80665 * inp.importance
    Sa = np.zeros_like(periods, dtype=float)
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
    Ss_g = 1.5 * inp.ag_g          # aproximación si no se conoce Ss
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
    """AS 1170.4 §6.4 — Sa = Cs · I"""
    # Site factor Ch(T) Tabla 6.4
    Ch_table = {"Ae": 0.8, "Be": 1.0, "Ce": 1.3, "De": 1.6, "Ee": 1.9}
    site_class = inp.soil_class if inp.soil_class.endswith("e") else \
                 {"A": "Ae", "B": "Be", "C": "Ce", "D": "De", "E": "Ee"}.get(
                     inp.soil_class, "Be"
                 )
    Ch = Ch_table.get(site_class, 1.0)
    kp = 1.0                        # probability factor (500 año=1)
    Sa = np.zeros_like(periods, dtype=float)
    for i, T in enumerate(periods):
        if T < 0.1:
            spectral = 0.8 * Ch + 2.5 * Ch * T / 0.1
        elif T <= 1.5:
            spectral = 2.75 * Ch / max(T, 0.05)
        else:
            spectral = 2.75 * Ch * (1.5 / max(T, 1e-9)) / max(T, 1e-9)
        Cs = kp * inp.ag_g * spectral * inp.importance
        Sa[i] = Cs * 9.80665 / inp.R_or_q
    return Sa


def _co_spectrum(periods: np.ndarray, inp: SpectrumInput) -> np.ndarray:
    """NSR-10 §A.2.6 — espectro de diseño Sa = α·Aa·Fa·I"""
    Fa_table = {"A": 0.8, "B": 1.0, "C": 1.2, "D": 1.5, "E": 1.7}
    Fv_table = {"A": 0.8, "B": 1.0, "C": 1.5, "D": 2.0, "E": 2.5}
    Fa = Fa_table.get(inp.soil_class, 1.2)
    Fv = Fv_table.get(inp.soil_class, 1.5)
    # ag ≈ Aa (NSR-10 zonificación)
    Aa = inp.ag_g
    Av = Aa  # simplificado
    SDS = 2.5 * Aa * Fa * inp.importance
    SD1 = 1.2 * Av * Fv * inp.importance
    Tc = SD1 / max(SDS, 1e-9)
    T0 = 0.2 * Tc
    TL = 4.0  # transición a largo periodo (NSR-10 A.2.6.1.3)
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
    """Despacha al espectro del código solicitado.

    Returns Sa(T) en m/s² (reducido por R o q).
    """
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
