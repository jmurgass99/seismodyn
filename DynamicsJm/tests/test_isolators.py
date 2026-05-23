"""Tests para ElastomericIsolator."""
import pytest
from math import pi

from dynamicsjm.systems.isolators import (
    GRAVITY,
    ElastomericIsolator,
    IsolatorGeometry,
)


class TestGeometry:
    def test_area_y_rigidez(self):
        g = IsolatorGeometry(G=0.4e6, diameter=0.8, total_rubber_height=0.2)
        assert g.area == pytest.approx(pi * 0.64 / 4, rel=1e-9)
        assert g.horizontal_stiffness == pytest.approx(0.4e6 * g.area / 0.2)

    def test_geometria_invalida(self):
        with pytest.raises(ValueError):
            IsolatorGeometry(G=-1, diameter=0.5, total_rubber_height=0.2)


class TestElastomericIsolator:
    def test_keff_alcanza_periodo_objetivo(self):
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8,
                                  total_rubber_height=0.20)
        W = 2.0e6
        T = 2.5
        K_eff = iso.required_keff(W, T)
        # T = 2π · √(M/K_eff)
        M = W / GRAVITY
        T_back = 2 * pi * (M / K_eff) ** 0.5
        assert T_back == pytest.approx(T, rel=1e-9)

    def test_bilinear_props(self):
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8,
                                  total_rubber_height=0.20)
        props = iso.bilinear_for(W=2.0e6, target_period=2.5)
        assert props.period_eff == 2.5
        assert props.Q_d == pytest.approx(0.05 * 2.0e6)
        assert props.K_eff > 0
        assert 0.0 <= props.damping_eff <= 0.35  # rango físico LRB

    def test_etabs_dict_keys(self):
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8,
                                  total_rubber_height=0.20)
        d = iso.etabs_link_properties(W=2.0e6, target_period=2.5)
        assert d["LinkType"] == "Rubber Isolator"
        for k in ("U1_KE", "U2_K_eff", "U2_Yield", "EffectivePeriod"):
            assert k in d
        assert d["EffectivePeriod"] == 2.5

    def test_qd_ratio_fuera_rango_levanta(self):
        with pytest.raises(ValueError):
            ElastomericIsolator(G=0.4e6, diameter=0.8,
                                total_rubber_height=0.20, qd_ratio=1.5)

    def test_W_negativo_levanta(self):
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8,
                                  total_rubber_height=0.20)
        with pytest.raises(ValueError):
            iso.required_keff(W=-1, target_period=2.0)
