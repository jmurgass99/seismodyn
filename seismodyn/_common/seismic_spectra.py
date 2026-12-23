"""
Espectros sísmicos de diseño — 5 códigos.

EU:  EN 1998-1 §3.2.2.2 / §3.2.2.5
AU:  AS 1170.4-2007 §6.4, Ch(T) de la Tabla 6.4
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
    R_or_q: float = 1.0            # R (US/CO) o q (EU/SG); en EU/SG, q > 1 activa §3.2.2.5
    Mw: float = 7.5                # AU usa M_w en spectrum hazard
    design_spectrum_ec8: bool = False  # fuerza §3.2.2.5 también con q = 1
    beta_ec8: float = 0.20         # β de §3.2.2.5(4)P; 0,2 recomendado, lo fija el Anejo Nacional
    av_g: float | None = None      # CO: Av (g); None = igual a ag_g (Aa)


def _eu_sg_spectrum(periods: np.ndarray, inp: SpectrumInput,
                      type1: bool = True) -> np.ndarray:
    """EN 1998-1 Tipo 1, Tabla 3.2: elástico (§3.2.2.2) o de diseño (§3.2.2.5).

    Con q > 1 se usa siempre el espectro de diseño, expresiones (3.13)-(3.16). NO es el
    elástico dividido por q: en T = 0 vale 2/3·a_g·S sea cual sea q, y a partir de T_C no
    baja de β·a_g.
    """
    params_t1 = {
        "A": (1.0, 0.15, 0.4, 2.0), "B": (1.2, 0.15, 0.5, 2.0),
        "C": (1.15, 0.20, 0.6, 2.0), "D": (1.35, 0.20, 0.8, 2.0),
        "E": (1.4, 0.15, 0.5, 2.0),
    }
    if inp.soil_class not in params_t1:
        raise ValueError(
            f"soil_class {inp.soil_class!r} no válida para {inp.code}: use una de {sorted(params_t1)}"
        )
    S, TB, TC, TD = params_t1[inp.soil_class]
    ag = inp.ag_g * 9.80665 * inp.importance
    q = inp.R_or_q
    if q < 1.0:
        raise ValueError(f"q = {q} no válido: el coeficiente de comportamiento de EC8 es >= 1")
    Sa = np.zeros_like(periods, dtype=float)
    if inp.design_spectrum_ec8 or q > 1.0:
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
        Sa[i] = val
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


# AS 1170.4-2007 Tabla 6.4 — Ch(T) por clase de sitio:
#   (rampa 0 < T <= 0.1 s: a + b·T,  meseta, c / T hasta 1.5 s,  d / T² para T > 1.5 s)
AS1170_4_TABLE_6_4: dict[str, tuple[float, float, float, float, float]] = {
    #      a     b      meseta  c      d
    "Ae": (0.8, 15.5, 2.35, 0.704, 1.056),
    "Be": (1.0, 19.4, 2.94, 0.88, 1.32),
    "Ce": (1.3, 23.8, 3.68, 1.25, 1.874),
    "De": (1.1, 25.8, 3.68, 1.98, 2.97),
    "Ee": (1.1, 25.8, 3.68, 3.08, 4.62),
}


def as1170_4_spectral_shape(T: float, site_class: str) -> float:
    """Ch(T) de la Tabla 6.4 de AS 1170.4-2007 (clases Ae-Ee)."""
    if site_class not in AS1170_4_TABLE_6_4:
        raise ValueError(
            f"Clase de sitio {site_class!r} no válida para AS 1170.4: use una de {sorted(AS1170_4_TABLE_6_4)}"
        )
    a, b, plateau, c, d = AS1170_4_TABLE_6_4[site_class]
    if T <= 0.1:
        return a + b * max(T, 0.0)
    if T <= 1.5:
        return min(plateau, c / T)
    return d / (T * T)


def _au_spectrum(periods: np.ndarray, inp: SpectrumInput) -> np.ndarray:
    """AS 1170.4 §6.4 — Sa = kp·Z·Ch(T)·I·g / R con Ch(T) de la Tabla 6.4."""
    site_class = inp.soil_class if inp.soil_class in AS1170_4_TABLE_6_4 else         {"A": "Ae", "B": "Be", "C": "Ce", "D": "De", "E": "Ee"}.get(inp.soil_class, inp.soil_class)
    if site_class not in AS1170_4_TABLE_6_4:
        raise ValueError(
            f"soil_class {inp.soil_class!r} no válida para AU: "
            f"use una de {sorted(AS1170_4_TABLE_6_4)} o A..E"
        )
    kp = 1.0                        # factor de probabilidad (periodo de retorno de 500 años)
    Sa = np.zeros_like(periods, dtype=float)
    for i, T in enumerate(periods):
        Cs = kp * inp.ag_g * as1170_4_spectral_shape(float(T), site_class) * inp.importance
        Sa[i] = Cs * 9.80665 / inp.R_or_q
    return Sa


def _co_spectrum(periods: np.ndarray, inp: SpectrumInput) -> np.ndarray:
    """NSR-10 §A.2.6.1, con Fa(Aa) y Fv(Av) interpolados de las Tablas A.2.4-3 y A.2.4-4."""
    from ..seismology.codes import SeismicCode
    from ..seismology.nsr10_map import _FA, _FV, _interp_factor

    Aa = inp.ag_g
    Av = Aa if inp.av_g is None else inp.av_g
    # _interp_factor rechaza un perfil desconocido (y el F, que exige estudio de sitio).
    Fa = _interp_factor(_FA, inp.soil_class, Aa)
    Fv = _interp_factor(_FV, inp.soil_class, Av)
    _, sa_g = SeismicCode.nsr10_spectrum(Aa, Av, Fa, Fv, inp.importance, periods=periods)
    return sa_g * 9.80665 / inp.R_or_q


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


__all__ = ["AS1170_4_TABLE_6_4", "SpectrumCode", "SpectrumInput", "as1170_4_spectral_shape", "multi_code_spectrum"]
