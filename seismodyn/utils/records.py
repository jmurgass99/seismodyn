"""
Loader for accelerograms (UPC course format, PEER/COSMOS extensions).

UPC course format (header lines starting with #):
    # units     : dm/s^2
    # time step : 0.02s
    <values>
"""
from __future__ import annotations
import numpy as np
import re
from typing import Tuple


UNIT_TO_MPS2 = {
    "m/s^2": 1.0, "m/s2": 1.0,
    "cm/s^2": 0.01, "cm/s2": 0.01, "gal": 0.01,
    "dm/s^2": 0.1,  "dm/s2": 0.1,
    "g": 9.80665,
    "mm/s^2": 1e-3,
}


class AccelerogramLoader:
    @staticmethod
    def load_upc(path: str) -> Tuple[np.ndarray, float, str]:
        """
        Load a UPC-style accelerogram and return (acc [m/s^2], dt [s], units_label).
        Header values are parsed automatically; everything else is read with loadtxt.
        """
        units = None
        dt    = None
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("#"):
                    break
                m_u = re.search(r"units\s*[:=]\s*(\S+)", line)
                if m_u:
                    units = m_u.group(1).strip().lower()
                m_dt = re.search(r"time\s*step\s*[:=]\s*([0-9.eE+-]+)", line)
                if m_dt:
                    dt = float(m_dt.group(1))

        data = np.loadtxt(path, comments="#")
        if units not in UNIT_TO_MPS2:
            # default assumption: data is already m/s^2 (no conversion)
            scale = 1.0
            units_label = units or "m/s^2 (assumed)"
        else:
            scale = UNIT_TO_MPS2[units]
            units_label = units
        if dt is None:
            raise ValueError(f"Could not parse time step from header of {path}.")
        return data * scale, dt, units_label

    @staticmethod
    def load_text_column(path: str, dt: float, unit: str = "g") -> Tuple[np.ndarray, float]:
        """
        Generic loader: single-column text file, user provides dt and units.
        """
        if unit not in UNIT_TO_MPS2:
            raise ValueError(f"Unknown unit {unit!r}. Use one of {list(UNIT_TO_MPS2)}.")
        data = np.loadtxt(path) * UNIT_TO_MPS2[unit]
        return data, dt

    @staticmethod
    def info(acc: np.ndarray, dt: float) -> dict:
        """Quick summary of an accelerogram."""
        return {
            "n_samples": int(acc.size),
            "duration_s": float(acc.size * dt),
            "dt_s": float(dt),
            "pga_m_s2": float(np.max(np.abs(acc))),
            "pga_g": float(np.max(np.abs(acc)) / 9.80665),
            "arias_intensity_m_s": float(np.pi / (2 * 9.80665) * np.trapezoid(acc ** 2, dx=dt)),
        }
