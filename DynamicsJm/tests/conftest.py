"""Configuracion compartida de pytest para DynamicsJm.

Carga el package en sys.path para ejecutar tests sin instalar el wheel,
y define fixtures comunes (paths, rng deterministico).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest


# tests/conftest.py -> parents[1] = DynamicsJm/DynamicsJm (donde vive `dynamicsjm/`)
REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_PARENT = REPO_ROOT
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))


# Scripts de ejercicio/smoke (UPC, Chopra, roadmap) pensados para correr con
# `python <archivo>`: hacen `sys.exit()` a nivel de módulo y NO tienen funciones
# test_ (0 tests de pytest). Al importarlos, pytest crasheaba la colección con
# INTERNALERROR. Se excluyen explícitamente de la colección.
collect_ignore = [
    "smoke_test.py",
    "test_chopra_extras.py",
    "test_continuum_fem.py",
    "test_extensions.py",
    "test_roadmap.py",
    "test_v56.py",
]


@pytest.fixture
def rng_seed_42():
    """Random Generator numpy con semilla fija para reproducibilidad."""
    import numpy as np

    return np.random.default_rng(42)


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def examples_dir() -> Path:
    return REPO_ROOT / "examples"
