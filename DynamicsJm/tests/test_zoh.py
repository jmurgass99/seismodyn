"""Tests para el integrador ZOH y el espectro de respuesta vía ZOH."""
import numpy as np
import pytest

from dynamicsjm.solvers.zoh import zoh_response_spectrum, zoh_sdof
from dynamicsjm.seismology.spectra import ResponseSpectrum


def _ricker(t: np.ndarray, fp: float = 2.0) -> np.ndarray:
    """Onda Ricker (segundo wavelet de Mexicano) para usar como acelerograma."""
    arg = (np.pi * fp * (t - 1.0 / fp)) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


class TestZOHSDoF:
    def test_validacion_parametros(self):
        ag = np.zeros(10)
        with pytest.raises(ValueError):
            zoh_sdof(ag, dt=0.01, period=-1)
        with pytest.raises(ValueError):
            zoh_sdof(ag, dt=-0.01, period=1.0)

    def test_input_cero_da_respuesta_cero(self):
        ag = np.zeros(100)
        out = zoh_sdof(ag, dt=0.01, period=1.0)
        assert np.allclose(out["u"], 0.0)
        assert np.allclose(out["v"], 0.0)
        assert np.allclose(out["a"], 0.0)

    def test_concuerda_con_newmark(self):
        """ZOH vs Newmark-β (gamma=0.5, beta=0.25): debe diferir < 5%."""
        from dynamicsjm.systems.sdof import SDOFSystem
        from dynamicsjm.solvers.direct import DirectSolver

        dt = 0.005
        t = np.arange(0, 5.0, dt)
        ag = _ricker(t) * 9.81  # ~1g amplitud

        T = 1.0
        omega = 2 * np.pi / T
        sys = SDOFSystem(mass=1.0, stiffness=omega**2, damping_ratio=0.05)
        u_nm, _, _ = DirectSolver.newmark_beta(sys, t, -ag)
        u_zoh = zoh_sdof(ag, dt=dt, period=T, damping=0.05)["u"]

        umax_nm = np.max(np.abs(u_nm))
        umax_zoh = np.max(np.abs(u_zoh))
        # Tolerancia ancha porque Newmark es 2do orden, ZOH es exacto entre
        # samples — esperamos diferencias < 5%.
        assert abs(umax_zoh - umax_nm) / umax_nm < 0.05


class TestZOHResponseSpectrum:
    def test_forma_resultado(self):
        ag = np.random.randn(2000) * 0.5
        periods = np.linspace(0.1, 3.0, 30)
        res = zoh_response_spectrum(ag, dt=0.01, periods=periods)
        assert res["Sd"].shape == periods.shape
        assert res["Sv"].shape == periods.shape
        assert res["Sa"].shape == periods.shape
        assert np.all(res["Sd"] >= 0)

    def test_periodo_cero_devuelve_pga(self):
        ag = np.array([0.0, 0.5, -1.5, 0.7, -0.1])
        res = zoh_response_spectrum(ag, dt=0.01, periods=np.array([0.0, 0.5]))
        assert res["Sa"][0] == pytest.approx(1.5)

    def test_integracion_via_responsespectrum_method_zoh(self):
        """`compute_spectra(method="zoh")` debe delegar al ZOH."""
        dt = 0.01
        t = np.arange(0, 4.0, dt)
        ag = _ricker(t) * 9.81
        periods = np.linspace(0.2, 2.0, 10)

        _, _, Sa_zoh = ResponseSpectrum.compute_spectra(
            ag, dt=dt, periods=periods, method="zoh"
        )
        _, _, Sa_nm = ResponseSpectrum.compute_spectra(
            ag, dt=dt, periods=periods, method="newmark"
        )
        # Ambos métodos deben dar PGA-coherente — diferencias < 10% en pico.
        rel = np.abs(Sa_zoh - Sa_nm) / np.maximum(Sa_nm, 1e-9)
        assert float(np.max(rel)) < 0.10

    def test_pseudo_relaciones_exactas(self):
        """Sv = Sd·ω y Sa = Sd·ω² por construcción (ω = 2π/T), para T > 0.

        Bloquea cualquier deriva futura entre las tres componentes del espectro
        (pseudo-velocidad y pseudo-aceleración derivan del desplazamiento).
        """
        t = np.arange(0, 4.0, 0.01)
        ag = _ricker(t) * 9.81
        periods = np.linspace(0.2, 3.0, 25)
        res = zoh_response_spectrum(ag, dt=0.01, periods=periods)
        omega = 2.0 * np.pi / periods
        assert np.allclose(res["Sv"], res["Sd"] * omega, rtol=1e-9, atol=1e-12)
        assert np.allclose(res["Sa"], res["Sd"] * omega**2, rtol=1e-9, atol=1e-12)

    def test_componentes_no_negativas(self):
        """Sd, Sv y Sa son no negativas (máximos de valores absolutos)."""
        t = np.arange(0, 4.0, 0.01)
        ag = _ricker(t) * 9.81
        periods = np.linspace(0.1, 3.0, 25)
        res = zoh_response_spectrum(ag, dt=0.01, periods=periods)
        assert np.all(res["Sd"] >= 0.0)
        assert np.all(res["Sv"] >= 0.0)
        assert np.all(res["Sa"] >= 0.0)

    def test_input_cero_da_espectro_cero(self):
        """Sin excitación, el espectro completo es cero en todos los periodos."""
        res = zoh_response_spectrum(
            np.zeros(500), dt=0.01, periods=np.array([0.3, 1.0, 2.5])
        )
        assert np.allclose(res["Sd"], 0.0)
        assert np.allclose(res["Sv"], 0.0)
        assert np.allclose(res["Sa"], 0.0)
