"""Jerarquía de excepciones tipadas de DynamicsJm.

Permite al caller (GUI, REST API, AI Copilot) diferenciar la naturaleza
del fallo y reaccionar apropiadamente:

    try:
        compute_modal(inp)
    except ConvergenceError as exc:
        # sugerir reducir dt, aumentar tolerancia
    except ModelError as exc:
        # validación de entrada
    except DynamicsJmError as exc:
        # fallback genérico
"""
from __future__ import annotations


class DynamicsJmError(Exception):
    """Base de todas las excepciones del paquete."""


class ModelError(DynamicsJmError):
    """El modelo estructural está mal definido (masas negativas, K singular, etc.)."""


class SolverError(DynamicsJmError):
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


class DependencyError(DynamicsJmError):
    """Falta un paquete opcional (streamlit, plotly, fastapi)."""


class ConfigurationError(DynamicsJmError):
    """Parámetro de configuración inválido o incompatible."""


__all__ = [
    "DynamicsJmError",
    "ModelError",
    "SolverError",
    "ConvergenceError",
    "IntegrationError",
    "DependencyError",
    "ConfigurationError",
]
