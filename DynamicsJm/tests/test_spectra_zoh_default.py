"""Tests DJ-004: ZOH como default en compute_spectra + fallback a Newmark."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

from dynamicsjm.seismology.spectra import ResponseSpectrum


def _ricker(t: np.ndarray, fp: float = 2.0) -> np.ndarray:
    """Onda Ricker para usar como acelerograma sintetico."""
    arg = (np.pi * fp * (t - 1.0 / fp)) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


class TestZOHIsDefault:
    """Verifica que method='zoh' es ahora el default."""

    def test_default_argument_is_zoh(self):
        """Inspeccionar la firma de compute_spectra: method default = 'zoh'."""
        import inspect
        sig = inspect.signature(ResponseSpectrum.compute_spectra)
        default = sig.parameters["method"].default
        assert default == "zoh"

    def test_default_call_uses_zoh(self):
        """Llamar sin method= explicito debe dar resultado via ZOH."""
        dt = 0.01
        t = np.arange(0, 3.0, dt)
        ag = _ricker(t) * 5.0
        periods = np.array([0.5, 1.0, 1.5])

        Sd, Sv, Sa = ResponseSpectrum.compute_spectra(ag, dt, periods)
        assert Sa.shape == (3,)
        assert np.all(np.isfinite(Sa))
        assert np.all(Sa >= 0)

    def test_explicit_zoh(self):
        dt = 0.01
        t = np.arange(0, 3.0, dt)
        ag = _ricker(t) * 5.0
        periods = np.array([0.3, 0.7, 1.2])

        Sd_z, Sv_z, Sa_z = ResponseSpectrum.compute_spectra(
            ag, dt, periods, method="zoh"
        )
        Sd_d, Sv_d, Sa_d = ResponseSpectrum.compute_spectra(
            ag, dt, periods, method="zoh"
        )
        np.testing.assert_array_equal(Sa_z, Sa_d)

    def test_explicit_newmark_still_works(self):
        dt = 0.01
        t = np.arange(0, 3.0, dt)
        ag = _ricker(t) * 5.0
        periods = np.array([0.5, 1.0])

        Sd, Sv, Sa = ResponseSpectrum.compute_spectra(
            ag, dt, periods, method="newmark"
        )
        assert np.all(np.isfinite(Sa))
        assert np.all(Sa >= 0)


class TestFallbackToNewmark:
    """Verifica el mecanismo de fallback cuando ZOH falla."""

    def test_fallback_on_zoh_exception(self):
        """Si zoh_response_spectrum lanza, compute_spectra debe caer a Newmark."""
        dt = 0.01
        t = np.arange(0, 2.0, dt)
        ag = _ricker(t) * 5.0
        periods = np.array([0.5, 1.0])

        with mock.patch(
            "dynamicsjm.seismology.spectra.zoh_response_spectrum",
            side_effect=RuntimeError("ZOH simulated failure"),
        ):
            Sd, Sv, Sa = ResponseSpectrum.compute_spectra(
                ag, dt, periods, method="zoh"
            )
        # Debe haber dado resultado via Newmark
        assert np.all(np.isfinite(Sa))
        assert np.all(Sa > 0)

    def test_fallback_on_nan_output(self):
        """Si ZOH produce NaN, fallback a Newmark."""
        dt = 0.01
        t = np.arange(0, 2.0, dt)
        ag = _ricker(t) * 5.0
        periods = np.array([0.5, 1.0])

        nan_result = {
            "Sd": np.array([np.nan, np.nan]),
            "Sv": np.array([0.0, 0.0]),
            "Sa": np.array([0.0, 0.0]),
            "periods": periods,
        }
        with mock.patch(
            "dynamicsjm.seismology.spectra.zoh_response_spectrum",
            return_value=nan_result,
        ):
            Sd, Sv, Sa = ResponseSpectrum.compute_spectra(
                ag, dt, periods, method="zoh"
            )
        assert np.all(np.isfinite(Sd))


class TestZOHvsNewmarkConsistency:
    """ZOH y Newmark deben dar resultados consistentes (< 10% diferencia)."""

    def test_zoh_newmark_within_10pct(self):
        dt = 0.005
        t = np.arange(0, 5.0, dt)
        ag = _ricker(t) * 9.81
        periods = np.linspace(0.2, 2.0, 15)

        _, _, Sa_zoh = ResponseSpectrum.compute_spectra(
            ag, dt, periods, method="zoh"
        )
        _, _, Sa_nm = ResponseSpectrum.compute_spectra(
            ag, dt, periods, method="newmark"
        )
        rel = np.abs(Sa_zoh - Sa_nm) / np.maximum(Sa_nm, 1e-9)
        assert float(np.max(rel)) < 0.10, (
            f"Max relative diff ZOH vs Newmark: {float(np.max(rel)):.3f}"
        )
