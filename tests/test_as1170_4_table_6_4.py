"""C_h(T) de la Tabla 6.4 de AS 1170.4-2007 (expresiones tomadas de la ayuda de RAM Structural System)."""
import numpy as np
import pytest

from seismodyn._common.seismic_spectra import AS1170_4_TABLE_6_4, SpectrumInput, as1170_4_spectral_shape, multi_code_spectrum

G = 9.80665
# clase → valores de la tabla en T = 0; 0,05; 0,1; 0,5; 1,0; 2,0 s
TABLE = {
    "Ae": (0.8, 0.8 + 15.5 * 0.05, 2.35, min(0.704 / 0.5, 2.35), 0.704, 1.056 / 4),
    "Be": (1.0, 1.0 + 19.4 * 0.05, 2.94, min(0.88 / 0.5, 2.94), 0.88, 1.32 / 4),
    "Ce": (1.3, 1.3 + 23.8 * 0.05, 3.68, 1.25 / 0.5, 1.25, 1.874 / 4),
    "De": (1.1, 1.1 + 25.8 * 0.05, 3.68, 3.68, 1.98, 2.97 / 4),
    "Ee": (1.1, 1.1 + 25.8 * 0.05, 3.68, 3.68, 3.08, 4.62 / 4),
}
T = np.array([0.0, 0.05, 0.1, 0.5, 1.0, 2.0])


@pytest.mark.parametrize("site_class", sorted(TABLE))
def test_spectral_shape_matches_table(site_class):
    got = [as1170_4_spectral_shape(t, site_class) for t in T]
    assert got == pytest.approx(TABLE[site_class], rel=1e-12)


@pytest.mark.parametrize("site_class", sorted(TABLE))
def test_dispatcher_uses_table(site_class):
    sa = multi_code_spectrum(T, SpectrumInput(code="AU", ag_g=0.2, soil_class=site_class, R_or_q=2.0))
    assert np.asarray(sa) / G == pytest.approx(0.2 * np.array(TABLE[site_class]) / 2.0, rel=1e-12)


def test_short_letters_map_to_site_classes_and_unknown_raises():
    a = multi_code_spectrum(T, SpectrumInput(code="AU", ag_g=0.1, soil_class="E"))
    b = multi_code_spectrum(T, SpectrumInput(code="AU", ag_g=0.1, soil_class="Ee"))
    assert np.allclose(a, b)
    with pytest.raises(ValueError):
        multi_code_spectrum(T, SpectrumInput(code="AU", ag_g=0.1, soil_class="Fe"))
    assert set(AS1170_4_TABLE_6_4) == set(TABLE)
