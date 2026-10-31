"""Jerarquía de excepciones tipadas de SeismoDyn.

Permite al caller (GUI, REST API, AI Copilot) diferenciar la naturaleza
del fallo y reaccionar apropiadamente:

    try:
        compute_modal(inp)
    except ConvergenceError as exc:
        # sugerir reducir dt, aumentar tolerancia
    except ModelError as exc:
        # validación de entrada
    except SeismoDynError as exc:
        # fallback genérico
"""
from __future__ import annotations


class SeismoDynError(Exception):
    """Base de todas las excepciones del paquete."""


class ModelError(SeismoDynError):
    """El modelo estructural está mal definido (masas negativas, K singular, etc.)."""


class SolverError(SeismoDynError):
    """Falla genérica del solver numérico."""


class ConvergenceError(SolverError):
    """El solver no convergió dentro del max_iter o tolerancia."""

    def __init__(self, message: str, *, iteration: int = -1,
                 residual: float = float("nan")) -> None:
        super().__init__(message)
        self.iteration = iteration
        self.residual = residual


class IntegrationError(SolverError):
    """Error en integración paso a paso (Newmark/Duhamel) — instabilidad, NaN."""


class DependencyError(SeismoDynError):
    """Falta un paquete opcional (streamlit, plotly, fastapi)."""


class ConfigurationError(SeismoDynError):
    """Parámetro de configuración inválido o incompatible."""


__all__ = [
    "SeismoDynError",
    "ModelError",
    "SolverError",
    "ConvergenceError",
    "IntegrationError",
    "DependencyError",
    "ConfigurationError",
]
