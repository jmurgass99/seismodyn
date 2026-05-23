"""
Aisladores elastoméricos — generador de propiedades para Nonlinear Links de
ETABS/SAP y para análisis MDOF aislado dentro de DynamicsJm.

Referencias:
    AASHTO Guide Specifications for Seismic Isolation Design (2014).
    Naeim & Kelly, *Design of Seismic Isolated Structures* (1999).
    Curso IEG 3520 — Aislamiento y Disipación.

Convención de unidades SI: G [Pa], dimensiones [m], pesos [N], periodos [s].
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Any

GRAVITY = 9.80665  # m/s²


@dataclass(frozen=True)
class IsolatorGeometry:
    """Geometría base de un aislador elastomérico circular.

    Args:
        G: módulo de corte efectivo del caucho [Pa].
        diameter: diámetro del disco de goma [m].
        total_rubber_height: espesor total de goma ``Tr`` [m]
            (suma de espesores de capas, sin acero de refuerzo).
    """
    G: float
    diameter: float
    total_rubber_height: float

    def __post_init__(self):
        for name, value in (
            ("G", self.G), ("diameter", self.diameter),
            ("total_rubber_height", self.total_rubber_height),
        ):
            if value <= 0:
                raise ValueError(f"{name} debe ser > 0 (recibido {value})")

    @property
    def area(self) -> float:
        """Área de la sección de goma [m²]."""
        return pi * self.diameter * self.diameter / 4.0

    @property
    def horizontal_stiffness(self) -> float:
        """Rigidez horizontal lineal-equivalente ``K_H = G·A/Tr`` [N/m]."""
        return self.G * self.area / self.total_rubber_height


@dataclass(frozen=True)
class IsolatorBilinearProps:
    """Propiedades bilineales para un Nonlinear Link en ETABS/SAP."""
    K_initial: float          # rigidez elástica inicial [N/m]
    K_eff: float              # rigidez efectiva al desplazamiento de diseño [N/m]
    Q_d: float                # fuerza característica (yield) [N]
    post_yield_ratio: float   # K_post / K_initial [adim]
    period_eff: float         # periodo efectivo bajo W [s]
    damping_eff: float        # razón de amortiguamiento efectivo [adim]

    def to_dict(self) -> dict[str, float]:
        return {
            "K_initial": self.K_initial,
            "K_eff": self.K_eff,
            "Q_d": self.Q_d,
            "post_yield_ratio": self.post_yield_ratio,
            "period_eff": self.period_eff,
            "damping_eff": self.damping_eff,
        }


class ElastomericIsolator:
    """Modelo de aislador elastomérico (LRB / HDRB) lineal-equivalente.

    El modelo usa la aproximación de Q_d ≈ 5% W (LRB típico AASHTO) y
    ``post_yield_ratio`` por defecto 0.10 — ambos editables.

    Examples:
        >>> iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
        >>> props = iso.bilinear_for(W=2.0e6, target_period=2.5)
        >>> props.period_eff
        2.5
    """

    def __init__(self, G: float, diameter: float, total_rubber_height: float,
                 qd_ratio: float = 0.05, post_yield_ratio: float = 0.10):
        self.geometry = IsolatorGeometry(G=G, diameter=diameter,
                                         total_rubber_height=total_rubber_height)
        if not (0 < qd_ratio < 1):
            raise ValueError("qd_ratio debe estar en (0, 1)")
        if not (0 < post_yield_ratio < 1):
            raise ValueError("post_yield_ratio debe estar en (0, 1)")
        self.qd_ratio = qd_ratio
        self.post_yield_ratio = post_yield_ratio

    def required_keff(self, W: float, target_period: float) -> float:
        """K_eff requerida para alcanzar el periodo objetivo bajo el peso W."""
        if W <= 0 or target_period <= 0:
            raise ValueError("W y target_period deben ser > 0")
        M = W / GRAVITY
        return M * (2.0 * pi / target_period) ** 2

    def bilinear_for(self, W: float, target_period: float,
                     design_displacement: float | None = None
                     ) -> IsolatorBilinearProps:
        """Propiedades bilineales calibradas a (W, T_target).

        Args:
            W: peso vertical soportado por el aislador [N].
            target_period: periodo efectivo deseado [s].
            design_displacement: desplazamiento de diseño D_d [m].
                Si es None se asume ``D_d = (g/(2π)²)·T·S_a`` con S_a=0.4g
                como estimación inicial — el usuario debería pasarlo en
                producción.
        """
        K_eff = self.required_keff(W, target_period)
        Q_d = self.qd_ratio * W
        K_post = self.post_yield_ratio * self.geometry.horizontal_stiffness
        K_initial = self.geometry.horizontal_stiffness

        if design_displacement is None:
            # Estimación: D_d ≈ (g/(2π)²)·T·S_a/g con S_a/g ≈ 0.4
            design_displacement = (GRAVITY / (2.0 * pi) ** 2) * target_period * 0.4

        # Amortiguamiento efectivo β_eff = (2/π)·(Q_d·(D_d - D_y))/(K_eff·D_d²)
        D_y = Q_d / max(K_initial - K_post, 1e-12)
        damping_eff = 0.0
        if design_displacement > D_y:
            damping_eff = (2.0 / pi) * (
                Q_d * (design_displacement - D_y)
                / (K_eff * design_displacement ** 2)
            )

        return IsolatorBilinearProps(
            K_initial=K_initial,
            K_eff=K_eff,
            Q_d=Q_d,
            post_yield_ratio=self.post_yield_ratio,
            period_eff=target_period,
            damping_eff=damping_eff,
        )

    def etabs_link_properties(self, W: float, target_period: float,
                              design_displacement: float | None = None
                              ) -> dict[str, Any]:
        """Diccionario listo para inyectarse en ETABS vía OAPI como Rubber
        Isolator (NLLink). Vertical y horizontal U2, U3 idénticos."""
        props = self.bilinear_for(W, target_period, design_displacement)
        K_vert = 1000.0 * props.K_initial  # rigidez axial muy alta (común en LRB)
        return {
            "LinkType": "Rubber Isolator",
            "U1_DOF": "Linear",            # axial
            "U1_KE": K_vert,
            "U2_DOF": "Nonlinear",
            "U2_KE": props.K_initial,
            "U2_K_eff": props.K_eff,
            "U2_Yield": props.Q_d,
            "U2_PostYieldRatio": props.post_yield_ratio,
            "U3_DOF": "Nonlinear",
            "U3_KE": props.K_initial,
            "U3_K_eff": props.K_eff,
            "U3_Yield": props.Q_d,
            "U3_PostYieldRatio": props.post_yield_ratio,
            "EffectivePeriod": props.period_eff,
            "EffectiveDamping": props.damping_eff,
        }


__all__ = [
    "GRAVITY",
    "IsolatorGeometry",
    "IsolatorBilinearProps",
    "ElastomericIsolator",
]
