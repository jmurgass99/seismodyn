"""
NSR-10 (Colombia) seismic map database.

Returns the design coefficients Aa, Av and the site-amplification factors
Fa, Fv for the soil type, ready to feed `SeismicCode.nsr10_spectrum`.

Aa/Av values come from NSR-10 Tabla A.2.3-2 (representative subset; the
implementation is data-driven so additional cities can be appended).
Fa/Fv come from NSR-10 Tablas A.2.4-3 and A.2.4-4.
"""
from __future__ import annotations
import unicodedata
from typing import Dict, Tuple


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.strip().lower()


# Subset of Colombian capitals / large cities (NSR-10 Apéndice A.4 - Tabla A.2.3-2)
NSR10_CITIES: Dict[str, Tuple[float, float, str]] = {
    # name -> (Aa, Av, default soil if unknown)
    "bogota":          (0.15, 0.20, "D"),
    "medellin":        (0.15, 0.20, "D"),
    "cali":            (0.25, 0.25, "D"),
    "barranquilla":    (0.10, 0.10, "D"),
    "cartagena":       (0.10, 0.10, "D"),
    "bucaramanga":     (0.25, 0.25, "D"),
    "pereira":         (0.25, 0.25, "D"),
    "manizales":       (0.25, 0.25, "D"),
    "armenia":         (0.25, 0.25, "D"),
    "ibague":          (0.20, 0.20, "D"),
    "neiva":           (0.25, 0.25, "D"),
    "pasto":           (0.25, 0.25, "D"),
    "popayan":         (0.25, 0.25, "D"),
    "tunja":           (0.20, 0.20, "D"),
    "villavicencio":   (0.35, 0.30, "D"),
    "santa marta":     (0.15, 0.10, "D"),
    "monteria":        (0.10, 0.15, "D"),
    "sincelejo":       (0.10, 0.15, "D"),
    "valledupar":      (0.10, 0.10, "D"),
    "riohacha":        (0.10, 0.10, "D"),
    "florencia":       (0.20, 0.20, "D"),
    "yopal":           (0.30, 0.25, "D"),
    "arauca":          (0.15, 0.15, "D"),
    "mocoa":           (0.25, 0.30, "D"),
    "cucuta":          (0.35, 0.30, "D"),
    "san andres":      (0.10, 0.10, "D"),
    "quibdo":          (0.35, 0.30, "D"),
    "leticia":         (0.05, 0.05, "D"),
}

# NSR-10 Tabla A.2.4-3 (Fa) and Tabla A.2.4-4 (Fv), as a function of soil type
# and Aa (Fa) / Av (Fv). Linear interp on Aa/Av; soil rows are A, B, C, D, E.
_FA = {
    # soil:    Aa=0.1, 0.2, 0.3, 0.4, 0.5
    "A":       (0.80, 0.80, 0.80, 0.80, 0.80),
    "B":       (1.00, 1.00, 1.00, 1.00, 1.00),
    "C":       (1.20, 1.20, 1.10, 1.00, 1.00),
    "D":       (1.60, 1.40, 1.20, 1.10, 1.00),
    "E":       (2.50, 1.70, 1.20, 0.90, 0.90),
}
_FV = {
    # soil:    Av=0.1, 0.2, 0.3, 0.4, 0.5
    "A":       (0.80, 0.80, 0.80, 0.80, 0.80),
    "B":       (1.00, 1.00, 1.00, 1.00, 1.00),
    "C":       (1.70, 1.60, 1.50, 1.40, 1.30),
    "D":       (2.40, 2.00, 1.80, 1.60, 1.50),
    "E":       (3.50, 3.20, 2.80, 2.40, 2.40),
}


def _interp_factor(table: Dict[str, Tuple], soil: str, coef: float) -> float:
    if soil not in table:
        raise ValueError(f"Unknown soil type {soil!r}. Use A, B, C, D or E.")
    row = table[soil]
    points = [0.1, 0.2, 0.3, 0.4, 0.5]
    if coef <= points[0]:
        return row[0]
    if coef >= points[-1]:
        return row[-1]
    for i in range(len(points) - 1):
        if points[i] <= coef <= points[i + 1]:
            t = (coef - points[i]) / (points[i + 1] - points[i])
            return row[i] + t * (row[i + 1] - row[i])
    return row[0]


class NSR10SeismicMap:
    """
    Lookup of NSR-10 seismic parameters by city + soil type.

    Example:
        params = NSR10SeismicMap.lookup("Bogotá", soil="D", importance=1.0)
        periods, sa = SeismicCode.nsr10_spectrum(**params)
    """

    @staticmethod
    def cities() -> list:
        return sorted(NSR10_CITIES.keys())

    @staticmethod
    def lookup(city: str, soil: str = None, importance: float = 1.0) -> dict:
        key = _norm(city)
        if key not in NSR10_CITIES:
            raise KeyError(f"City {city!r} not in NSR-10 map. "
                           f"Try one of: {NSR10SeismicMap.cities()[:8]}...")
        Aa, Av, default_soil = NSR10_CITIES[key]
        soil = (soil or default_soil).upper()
        Fa = _interp_factor(_FA, soil, Aa)
        Fv = _interp_factor(_FV, soil, Av)
        return {
            "aa": Aa, "av": Av,
            "fa": Fa, "fv": Fv,
            "i": float(importance),
            "city": key, "soil": soil,
        }

    @staticmethod
    def add_city(name: str, Aa: float, Av: float, default_soil: str = "D"):
        NSR10_CITIES[_norm(name)] = (float(Aa), float(Av), default_soil)
