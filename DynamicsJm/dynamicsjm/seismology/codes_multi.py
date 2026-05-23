"""
Espectros de diseño multi-código — wrapper conveniente sobre
_platform.codes.seismic_spectra para uso desde DynamicsJm.

Si `_platform` no está disponible, devuelve None (modo opcional).
"""
from __future__ import annotations

from typing import Any

import numpy as np


def design_spectrum(code: str, ag_g: float, periods: np.ndarray,
                     soil_class: str = "B",
                     importance: float = 1.0,
                     R_or_q: float = 1.0) -> np.ndarray | None:
    """Devuelve Sa(T) en m/s² según el código.

    Codes admitidos: 'EU', 'AU', 'SG', 'US', 'CO'.
    """
    try:
        import sys
        from pathlib import Path
        # Importar _platform.codes desde el workspace
        workspace = Path(__file__).resolve().parents[5]
        if str(workspace) not in sys.path:
            sys.path.insert(0, str(workspace))
        from _platform.codes.seismic_spectra import (  # type: ignore
            SpectrumInput, multi_code_spectrum,
        )
    except ImportError:
        return None
    return multi_code_spectrum(
        np.asarray(periods),
        SpectrumInput(code=code, ag_g=ag_g, soil_class=soil_class,
                       importance=importance, R_or_q=R_or_q),
    )


__all__ = ["design_spectrum"]
