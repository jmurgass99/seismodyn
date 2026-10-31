"""Tests de la jerarquía de excepciones."""
from __future__ import annotations
import pytest

from seismodyn.exceptions import (
    SeismoDynError, ModelError, SolverError,
    ConvergenceError, IntegrationError,
    DependencyError, ConfigurationError,
)


def test_hierarchy():
    assert issubclass(ModelError, SeismoDynError)
    assert issubclass(SolverError, SeismoDynError)
    assert issubclass(ConvergenceError, SolverError)
    assert issubclass(IntegrationError, SolverError)
    assert issubclass(DependencyError, SeismoDynError)
    assert issubclass(ConfigurationError, SeismoDynError)


def test_convergence_carries_metadata():
    exc = ConvergenceError("no convergió", iteration=42, residual=1e-3)
    assert exc.iteration == 42
    assert exc.residual == 1e-3


def test_can_catch_specific_via_base():
    with pytest.raises(SeismoDynError):
        raise ConvergenceError("x")
    with pytest.raises(SolverError):
        raise IntegrationError("x")


def test_can_catch_specific_directly():
    with pytest.raises(ConvergenceError):
        raise ConvergenceError("x")
