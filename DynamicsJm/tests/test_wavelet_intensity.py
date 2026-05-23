"""Tests para wavelet_intensity."""
import numpy as np
import pytest
from dynamicsjm.analysis.wavelet_intensity import (
    arias_intensity,
    significant_duration,
    bracketed_duration,
    intensity_metrics,
    stft_energy_bands,
)


def _synthetic_acc():
    dt = 0.01
    t = np.arange(0, 20, dt)
    # Pulso senoidal modulado con envolvente
    env = np.exp(-((t - 10) ** 2) / 6.0)
    a = 3.0 * env * np.sin(2 * np.pi * 2.0 * t)
    return a, dt


def test_arias_increases_monotonically():
    a, dt = _synthetic_acc()
    ia = arias_intensity(a, dt)
    assert ia[0] >= 0
    assert ia[-1] > ia[0]
    # Monotonía
    assert np.all(np.diff(ia) >= -1e-12)


def test_significant_duration_positive():
    a, dt = _synthetic_acc()
    d = significant_duration(a, dt)
    assert 0.5 < d < 20.0


def test_bracketed_zero_below_threshold():
    a = np.zeros(100)
    assert bracketed_duration(a, 0.01, threshold=0.1) == 0.0


def test_intensity_metrics_codes():
    a, dt = _synthetic_acc()
    for code in ("ASCE", "EU", "NSR", "AS", "SG"):
        r = intensity_metrics(a, dt, code=code)
        assert r.arias_total > 0
        assert r.peak_acc > 2.0
    with pytest.raises(ValueError):
        intensity_metrics(a, dt, code="ZZ")


def test_stft_energy_bands_shape():
    a, dt = _synthetic_acc()
    bands = [(0.1, 1.0), (1.0, 4.0), (4.0, 20.0)]
    E = stft_energy_bands(a, dt, bands, window_s=2.0)
    assert E.shape[1] == 3
    # La banda 1-4 Hz debe tener más energía
    total = E.sum(axis=0)
    assert total[1] > total[0]
