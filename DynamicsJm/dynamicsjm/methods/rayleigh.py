"""
Rayleigh's method: continuous beam / column reduced to an equivalent SDOF.

Equivalent mass and stiffness from an assumed shape function psi(x):
    m_eq = int_0^L rho*A * psi(x)^2 dx + sum_i psi(x_i)^2 * m_i
    k_eq = int_0^L EI    * psi''(x)^2 dx

References: UPC `traffic_signal.py`; Problems PDF Ex.3, Ex.6, Ex.7, Ex.9, Ex.12.
"""
from __future__ import annotations
import numpy as np
from typing import Callable, Sequence, Tuple
from scipy.integrate import quad

from ..systems.sdof import SDOFSystem


class ShapeFunctions:
    """Catalog of common shape functions. Each returns (psi, psi'')."""

    @staticmethod
    def cantilever_polynomial(L: float):
        # psi = (x/L)^2 ; satisfies psi(0)=psi'(0)=0
        def psi(x): return (x / L) ** 2
        def d2(x):  return np.full_like(np.asarray(x, dtype=float), 2.0 / L**2)
        return psi, d2

    @staticmethod
    def cantilever_trigonometric(L: float):
        # psi = 1 - cos(pi*x/(2L)) ; satisfies psi(0)=psi'(0)=0, psi''(L)=0
        def psi(x): return 1.0 - np.cos(np.pi * x / (2 * L))
        def d2(x):  return (np.pi / (2 * L)) ** 2 * np.cos(np.pi * x / (2 * L))
        return psi, d2

    @staticmethod
    def simple_beam_parabola(L: float):
        # psi = 4 x (L-x) / L^2 ; satisfies psi(0)=psi(L)=0
        def psi(x): return 4.0 * x * (L - x) / L**2
        def d2(x):  return np.full_like(np.asarray(x, dtype=float), -8.0 / L**2)
        return psi, d2

    @staticmethod
    def simple_beam_sine(L: float):
        # psi = sin(pi x / L)
        def psi(x): return np.sin(np.pi * x / L)
        def d2(x):  return -(np.pi / L) ** 2 * np.sin(np.pi * x / L)
        return psi, d2

    @staticmethod
    def building_linear(H: float):
        # First-mode approximation for shear buildings: psi = z/H
        def psi(z): return z / H
        def d2(z):  return np.zeros_like(np.asarray(z, dtype=float))
        return psi, d2


class CrossSection:
    """Helpers for the section properties used in the traffic-signal exercise."""

    @staticmethod
    def circular_tube(diameter: float, thickness: float, density: float, E: float) -> Tuple[float, float]:
        """Return (linear_density [kg/m], EI [N m^2]) for a thin circular tube."""
        r_out = diameter / 2.0
        r_in  = r_out - thickness
        A     = np.pi * (r_out**2 - r_in**2)
        I     = np.pi / 4.0 * (r_out**4 - r_in**4)
        return density * A, E * I

    @staticmethod
    def rectangular_tube(width: float, depth: float, thickness: float,
                         density: float, E: float) -> Tuple[float, float]:
        A_out = width * depth
        A_in  = (width - 2 * thickness) * (depth - 2 * thickness)
        A     = A_out - A_in
        I_out = width * depth**3 / 12.0
        I_in  = (width - 2 * thickness) * (depth - 2 * thickness)**3 / 12.0
        return density * A, E * (I_out - I_in)

    @staticmethod
    def plate(width: float, height: float, thickness: float, density: float) -> float:
        """Lumped mass of a thin sign plate (kg)."""
        return density * width * height * thickness

    @staticmethod
    def circular_plate(diameter: float, thickness: float, density: float) -> float:
        return density * np.pi * (diameter / 2.0) ** 2 * thickness


class RayleighMethod:
    """
    Convert a continuous beam/column with given EI and rho*A into an
    equivalent SDOF system using an assumed shape function.

    Optionally, point masses can be added at given coordinates.
    """

    @staticmethod
    def equivalent_sdof(
        L: float,
        EI: float,
        rho_A: float,
        psi: Callable,
        d2psi: Callable,
        point_masses: Sequence[Tuple[float, float]] = (),
        damping_ratio: float = 0.0,
    ) -> SDOFSystem:
        """
        Parameters
        ----------
        L : length of the beam/column
        EI : flexural stiffness (constant along the length)
        rho_A : linear density (kg/m)
        psi, d2psi : callables psi(x), psi''(x)
        point_masses : iterable of (x_i, m_i)
        damping_ratio : ratio applied to the equivalent SDOF
        """
        m_distrib, _ = quad(lambda x: rho_A * psi(x) ** 2, 0.0, L)
        k_distrib, _ = quad(lambda x: EI    * d2psi(x) ** 2, 0.0, L)
        m_point = sum(mi * psi(xi) ** 2 for xi, mi in point_masses)
        m_eq = m_distrib + m_point
        k_eq = k_distrib
        if m_eq <= 0 or k_eq <= 0:
            raise ValueError("Non-positive equivalent mass or stiffness. "
                             "Check the shape function and properties.")
        return SDOFSystem(mass=m_eq, stiffness=k_eq, damping_ratio=damping_ratio)

    @staticmethod
    def equivalent_force(F_distrib: Callable, psi: Callable, L: float) -> float:
        """Generalized force F_eq = int_0^L F(x) * psi(x) dx for a distributed load."""
        val, _ = quad(lambda x: F_distrib(x) * psi(x), 0.0, L)
        return val
