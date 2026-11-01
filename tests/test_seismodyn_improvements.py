from __future__ import annotations

import numpy as np
import pytest

from seismodyn._common.seismic_spectra import SpectrumInput, multi_code_spectrum
from seismodyn.analysis.ida import IncrementalDynamicAnalysis
from seismodyn.continuum.beam import ContinuousBeam
from seismodyn.control.base_isolation import BaseIsolator, TunedMassDamper
from seismodyn.methods.condensation import CaugheyDamping
from seismodyn.systems.mdof import MDOFSystem
from seismodyn.utils.signal import SignalProcessor


def test_continuous_beam_fixed_pinned_modes():
    beam = ContinuousBeam(L=6.0, EI=210e9 * 8.0e-5, rho_A=7850.0 * 0.01, boundary="fixed_pinned")
    freqs = beam.frequencies(n_modes=3)
    assert len(freqs) == 3
    assert freqs[0] > 0.0
    x = np.linspace(0.0, 6.0, 50)
    phi1 = beam.mode_shape(1, x)
    assert abs(phi1[0]) < 1e-12
    assert abs(phi1[-1]) < 1e-9


def test_base_isolator_and_tmd_get_force():
    iso = BaseIsolator(k_initial=2.0e6, damping_ratio=0.05)
    assert iso.get_force(0.05, 0.20) == pytest.approx(2.0e6 * 0.05 + 2.0 * 0.05 * 2.0e6 * 0.20)

    tmd = TunedMassDamper(mass=5_000.0, frequency=1.5, damping_ratio=0.05)
    assert tmd.get_force(0.10, -0.10) == pytest.approx(tmd.k * 0.10 - tmd.c * 0.10)


def test_caughey_modal_damping_matrix_orthogonality():
    M = np.diag([1000.0, 1000.0, 1000.0])
    K = np.array([
        [2.0e6, -1.0e6, 0.0],
        [-1.0e6, 2.0e6, -1.0e6],
        [0.0, -1.0e6, 1.0e6],
    ])
    zetas = [0.02, 0.05, 0.08]
    C = CaugheyDamping.modal_damping_matrix(M, K, zetas)
    assert C.shape == (3, 3)
    assert np.allclose(C, C.T, atol=1e-8)
    eigvals = np.linalg.eigvalsh(C)
    assert np.all(eigvals > 0.0)


def test_au_spectrum_plateau_and_ec8_design_spectrum():
    periods = np.array([0.05, 0.10, 0.20, 0.30, 1.00])
    inp_au = SpectrumInput(code="AU", ag_g=0.08, soil_class="Ce")
    sa = multi_code_spectrum(periods, inp_au)
    assert sa[1] == pytest.approx(sa[2], rel=1e-9)
    assert sa[2] == pytest.approx(sa[3], rel=1e-9)

    inp_ec8 = SpectrumInput(
        code="EU",
        ag_g=0.25,
        soil_class="B",
        R_or_q=4.0,
        design_spectrum_ec8=True,
    )
    sa_ec8 = multi_code_spectrum(np.array([0.20, 2.00]), inp_ec8)
    assert sa_ec8[-1] >= 0.20 * 0.25 * 9.80665 - 1e-9


def test_signal_baseline_correction_velocity_detrend():
    dt = 0.01
    t = np.arange(0.0, 10.0, dt)
    acc = np.sin(2.0 * np.pi * 2.0 * t) + 0.05 + 0.01 * t
    corr = SignalProcessor.baseline_correction(acc, velocity_detrend=True, dt=dt)
    vel_end = float(np.trapezoid(corr, dx=dt)) if hasattr(np, "trapezoid") else float(np.trapz(corr, dx=dt))
    assert abs(vel_end) < 0.05


def test_ida_bilinear_yield_drift_amplification():
    M = np.diag([10_000.0, 10_000.0])
    K = np.array([[2.0e6, -1.0e6], [-1.0e6, 1.0e6]])
    C = 0.02 * M + 0.001 * K
    sys = MDOFSystem(mass_matrix=M, stiffness_matrix=K, damping_matrix=C)
    dt = 0.02
    t = np.arange(0.0, 4.0, dt)
    rec = np.sin(2.0 * np.pi * 1.5 * t) * np.exp(-0.3 * t)
    ida = IncrementalDynamicAnalysis(sys, rec, dt)
    res_el = ida.run([0.1, 0.3])
    res_in = ida.run([0.1, 0.3], yield_drift=0.001, post_yield_ratio=0.05)
    assert res_in["drift_array"][-1] > res_el["drift_array"][-1]
