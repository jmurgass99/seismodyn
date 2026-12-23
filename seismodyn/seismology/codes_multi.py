"""
Espectros de diseño multi-código — wrapper conveniente sobre
_platform.codes.seismic_spectra para uso desde SeismoDyn.

Si `_platform` no está disponible, devuelve None (modo opcional).
"""
from __future__ import annotations

from typing import Any

import numpy as np


def design_spectrum(code: str, ag_g: float, periods: np.ndarray,
                     soil_class: str = "B",
                     importance: float = 1.0,
                     R_or_q: float = 1.0,
                     beta: float = 0.20,
                     av_g: float | None = None) -> np.ndarray | None:
    """Devuelve Sa(T) en m/s² según el código.

    EU/SG: con ``R_or_q`` = 1 es el espectro elástico (§3.2.2.2); con q > 1, el de
    diseño (§3.2.2.5), con límite inferior ``beta``·a_g.
    CO: ``ag_g`` es Aa; ``av_g`` es Av y, si no se da, se toma igual a Aa.

    Codes admitidos: 'EU', 'AU', 'SG', 'US', 'CO'.
    """
    from .._common.seismic_spectra import SpectrumInput, multi_code_spectrum
    return multi_code_spectrum(
        np.asarray(periods),
        SpectrumInput(code=code, ag_g=ag_g, soil_class=soil_class,
                       importance=importance, R_or_q=R_or_q,
                       beta_ec8=beta, av_g=av_g),
    )


__all__ = ["design_spectrum"]
