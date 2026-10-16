"""B54 (§8.25): `DriftMLPredictor` declara y valida las unidades de masa y capacidad.

`FEATURE_NAMES` nombraba `total_mass_t` y `base_shear_capacity_kN` (las unidades tras
dividir por `1e3`), mientras que `features(n_stories, T1, total_mass, base_shear_capacity, pga)`
y `predict(...)` dividían `/ 1e3` a pelo esperando `kg` y `N` sin declararlo en la firma
ni admitir unidades explícitas (`mass_unit="t"`, `force_unit="kN"`).
"""
from __future__ import annotations

import numpy as np
import pytest

from dynamicsjm.analysis.ml_predictor import DriftMLPredictor


def test_features_en_kg_y_N_coincide_con_features_en_t_y_kN() -> None:
    vec_si = DriftMLPredictor.features(
        5, 0.55, 1_200_000.0, 3_500_000.0, 0.25, mass_unit="kg", force_unit="N"
    )
    vec_ing = DriftMLPredictor.features(
        5, 0.55, 1_200.0, 3_500.0, 0.25, mass_unit="t", force_unit="kN"
    )
    np.testing.assert_allclose(vec_si, vec_ing)
    assert vec_si[2] == pytest.approx(1200.0)
    assert vec_si[3] == pytest.approx(3500.0)


def test_unidad_desconocida_lanza_value_error() -> None:
    with pytest.raises(ValueError, match="mass_unit"):
        DriftMLPredictor.features(5, 0.5, 1000.0, 2000.0, 0.2, mass_unit="lb")
    with pytest.raises(ValueError, match="force_unit"):
        DriftMLPredictor.features(5, 0.5, 1000.0, 2000.0, 0.2, force_unit="kip")


def test_predict_publica_input_units_y_da_mismo_veredicto_en_ambos_sistemas() -> None:
    pytest.importorskip("sklearn")
    pred = DriftMLPredictor().fit()
    r_si = pred.predict(3, 0.30, 900_000.0, 2_500_000.0, 0.30)
    r_tkN = pred.predict(
        3, 0.30, 900.0, 2_500.0, 0.30, mass_unit="t", force_unit="kN"
    )

    assert r_si["max_drift_pred"] == pytest.approx(r_tkN["max_drift_pred"])
    assert r_si["exceeds_1pct_limit"] == r_tkN["exceeds_1pct_limit"]
    assert r_si["input_units"] == {
        "T1": "s",
        "total_mass": "kg",
        "base_shear_capacity": "N",
        "pga": "g",
    }
    assert r_tkN["input_units"]["total_mass"] == "t"
    assert r_tkN["input_units"]["base_shear_capacity"] == "kN"
