# -*- coding: utf-8 -*-
"""Meseta de desplazamiento del espectro EC8 por defecto del DDBD y techo de frecuencia del TLD.

- EC8: para T > T_D, S_e ∝ 1/T² y S_d = S_e·(T/2π)² es constante hasta T_E. Hasta 2026-11-01
  `_default_ec8_displacement_spectrum` multiplicaba por (T_D/2π)² y S_d decaía como 1/T².
- TLD: f = (1/2π)·√(g/L·tanh(πh/L)) tiene techo f_max = (1/2π)·√(g/L). Hasta 2026-11-01 un
  objetivo por encima del techo «saturaba» a h = 5·L y devolvía f_TLD = f_target.
"""
from __future__ import annotations

from math import pi, sqrt, tanh

import pytest

from seismodyn.services.ddbd import _default_ec8_displacement_spectrum
from seismodyn.systems.tld import GRAVITY, TLDInput, design_tld


def test_ec8_displacement_spectrum_is_flat_beyond_TD():
    Sd = _default_ec8_displacement_spectrum(ag=0.30, Tc=0.6, TD=2.0, xi=0.05)
    assert Sd(2.0) == pytest.approx(Sd(2.5)) == pytest.approx(Sd(4.0))
    assert Sd(1.999) == pytest.approx(Sd(2.001), rel=1e-3)
    # meseta = a_g·2,5·η·T_C·T_D/(4π²)
    assert Sd(3.0) == pytest.approx(0.30 * 9.81 * 2.5 * 1.0 * 0.6 * 2.0 / (4 * pi ** 2), rel=1e-9)
    # rama T_C–T_D lineal en T
    assert Sd(1.2) == pytest.approx(2 * Sd(0.6), rel=1e-9)


def test_tld_rejects_unreachable_frequency_and_reports_true_frequency():
    with pytest.raises(ValueError, match="no es alcanzable"):
        design_tld(TLDInput(f_target_Hz=0.5, tank_length_m=2.0))
    r = design_tld(TLDInput(f_target_Hz=0.3, tank_length_m=1.5, mass_ratio=0.02, M_main_kg=5e5))
    f_check = sqrt(GRAVITY / 1.5 * tanh(pi * r.liquid_depth_m / 1.5)) / (2 * pi)
    assert r.f_TLD_Hz == pytest.approx(0.3, rel=1e-9)
    assert f_check == pytest.approx(0.3, rel=1e-9)
    assert r.liquid_depth_m < 5 * 1.5
