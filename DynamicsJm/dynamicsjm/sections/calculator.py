"""
Cross-section property calculator: area A, second moment of area I, elastic
section modulus S = I/c, plastic modulus Z. Used to fill EI and rho*A in the
Rayleigh / ContinuousBeam workflows without having to compute by hand.

All shapes are aligned with the strong axis being x; results are about that
axis unless noted. Units are SI throughout (m, kg, N).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class SectionProperties:
    A: float       # area [m^2]
    I_x: float     # second moment of area about x [m^4]
    I_y: float     # second moment about y [m^4]
    S_x: float     # elastic section modulus about x [m^3]
    Z_x: float     # plastic section modulus about x [m^3]
    c_top: float   # distance from neutral axis to top fibre [m]
    c_bot: float   # distance to bottom fibre [m]

    @property
    def radius_of_gyration_x(self) -> float:
        return float(np.sqrt(self.I_x / self.A))

    def EI(self, E: float) -> float:
        return E * self.I_x

    def linear_density(self, rho: float) -> float:
        """rho*A in kg/m given material density in kg/m^3."""
        return rho * self.A


# ----------------------------------------------------------------
class Rectangular:
    @staticmethod
    def section(b: float, h: float) -> SectionProperties:
        A = b * h
        I_x = b * h**3 / 12.0
        I_y = h * b**3 / 12.0
        S_x = I_x / (h / 2.0)
        Z_x = b * h**2 / 4.0
        return SectionProperties(A=A, I_x=I_x, I_y=I_y,
                                 S_x=S_x, Z_x=Z_x,
                                 c_top=h/2, c_bot=h/2)


class Circular:
    @staticmethod
    def section(d: float) -> SectionProperties:
        A = np.pi * d**2 / 4
        I = np.pi * d**4 / 64
        S = I / (d / 2)
        Z = d**3 / 6
        return SectionProperties(A=A, I_x=I, I_y=I, S_x=S, Z_x=Z,
                                 c_top=d/2, c_bot=d/2)


class HollowCircular:
    @staticmethod
    def section(d_outer: float, thickness: float) -> SectionProperties:
        r_o = d_outer / 2.0
        r_i = r_o - thickness
        if r_i <= 0:
            raise ValueError("Wall thickness too large for the given diameter.")
        A = np.pi * (r_o**2 - r_i**2)
        I = np.pi / 4.0 * (r_o**4 - r_i**4)
        S = I / r_o
        Z = (4.0/3.0) * (r_o**3 - r_i**3)
        return SectionProperties(A=A, I_x=I, I_y=I, S_x=S, Z_x=Z,
                                 c_top=r_o, c_bot=r_o)


class HollowRectangular:
    @staticmethod
    def section(b: float, h: float, thickness: float) -> SectionProperties:
        outer = Rectangular.section(b, h)
        bi = b - 2*thickness
        hi = h - 2*thickness
        if bi <= 0 or hi <= 0:
            raise ValueError("Wall thickness too large for the given dimensions.")
        inner = Rectangular.section(bi, hi)
        A = outer.A - inner.A
        I_x = outer.I_x - inner.I_x
        I_y = outer.I_y - inner.I_y
        S_x = I_x / (h / 2)
        Z_x = (b*h**2 - bi*hi**2) / 4.0
        return SectionProperties(A=A, I_x=I_x, I_y=I_y,
                                 S_x=S_x, Z_x=Z_x,
                                 c_top=h/2, c_bot=h/2)


class IShape:
    """
    Symmetric I/W-section. b_f = flange width, t_f = flange thickness,
    h = total depth, t_w = web thickness.
    """
    @staticmethod
    def section(b_f: float, t_f: float, h: float, t_w: float) -> SectionProperties:
        h_w = h - 2 * t_f                              # web height
        if h_w <= 0:
            raise ValueError("Flange thickness too large.")
        # Areas
        A_f = b_f * t_f
        A_w = t_w * h_w
        A = 2 * A_f + A_w
        # I about strong axis (x)
        I_x = (2 * (b_f * t_f**3 / 12 + A_f * ((h - t_f) / 2) ** 2)
               + t_w * h_w**3 / 12)
        # I about weak axis (y)
        I_y = (2 * (t_f * b_f**3 / 12)
               + h_w * t_w**3 / 12)
        S_x = I_x / (h / 2.0)
        # Plastic modulus Z_x = sum |y_i| * A_i above centroid
        Z_x = 2 * A_f * ((h - t_f) / 2.0) + (t_w * h_w**2 / 4.0)
        return SectionProperties(A=A, I_x=I_x, I_y=I_y,
                                 S_x=S_x, Z_x=Z_x,
                                 c_top=h/2, c_bot=h/2)


class TShape:
    """T-section: flange on top of a web.

    b_f, t_f = flange width and thickness (top)
    b_w, h_w = web width and total web height below flange
    """
    @staticmethod
    def section(b_f: float, t_f: float, b_w: float, h_w: float) -> SectionProperties:
        A_f = b_f * t_f
        A_w = b_w * h_w
        A = A_f + A_w
        # Centroid measured from the top of the flange
        y_f = t_f / 2.0
        y_w = t_f + h_w / 2.0
        y_bar = (A_f * y_f + A_w * y_w) / A
        I_f = b_f * t_f**3 / 12 + A_f * (y_bar - y_f)**2
        I_w = b_w * h_w**3 / 12 + A_w * (y_bar - y_w)**2
        I_x = I_f + I_w
        h_total = t_f + h_w
        c_top = y_bar
        c_bot = h_total - y_bar
        S_x = I_x / max(c_top, c_bot)
        # Plastic modulus (assuming plastic neutral axis somewhere in the web)
        Z_x = 0.5 * (A_f * abs(c_top - y_f) + A_w * abs(c_bot - h_w/2 - t_f))
        return SectionProperties(A=A, I_x=I_x, I_y=0.0,    # weak-axis not relevant
                                 S_x=S_x, Z_x=Z_x,
                                 c_top=c_top, c_bot=c_bot)


class CompositeSection:
    """Compose section properties by parallel-axis theorem."""

    def __init__(self):
        self._parts: List[tuple[SectionProperties, float]] = []   # (props, offset)

    def add(self, props: SectionProperties, offset_y: float = 0.0):
        self._parts.append((props, offset_y))
        return self

    def section(self) -> SectionProperties:
        A_tot = sum(p.A for p, _ in self._parts)
        if A_tot <= 0:
            raise ValueError("Empty composite section.")
        # Centroid measured from same origin
        y_bar = sum((p.A * (off + (p.c_top - p.c_bot)/2.0))
                    for p, off in self._parts) / A_tot
        I_x = 0.0
        for p, off in self._parts:
            y_part = off + (p.c_top - p.c_bot)/2.0
            d = y_part - y_bar
            I_x += p.I_x + p.A * d**2
        c_top = max(off + p.c_top for p, off in self._parts) - y_bar
        c_bot = y_bar - min(off - p.c_bot for p, off in self._parts)
        S_x = I_x / max(c_top, c_bot)
        return SectionProperties(A=A_tot, I_x=I_x, I_y=0.0,
                                 S_x=S_x, Z_x=0.0,
                                 c_top=c_top, c_bot=c_bot)
