"""Tests para generación estocástica de acelerogramas."""
import numpy as np

from dynamicsjm.seismology.stochastic import (
    StochasticInput, generate_stochastic_accelerogram,
)


def test_generador_devuelve_longitud_correcta():
    inp = StochasticInput(duration_s=10, dt_s=0.01, Mw=6.5, R_km=20,
                          seed=42)
    ag = generate_stochastic_accelerogram(inp)
    assert ag.shape[0] == int(10 / 0.01)


def test_PGA_target_se_alcanza():
    inp = StochasticInput(duration_s=10, dt_s=0.01, Mw=6.0, R_km=20,
                          PGA_target_g=0.3, seed=1)
    ag = generate_stochastic_accelerogram(inp)
    pga = float(np.max(np.abs(ag))) / 9.80665
    assert pga == pytest.approx(0.3, rel=1e-6)


def test_seed_reproducible():
    a1 = generate_stochastic_accelerogram(StochasticInput(seed=99))
    a2 = generate_stochastic_accelerogram(StochasticInput(seed=99))
    assert np.allclose(a1, a2)


import pytest  # noqa: E402
