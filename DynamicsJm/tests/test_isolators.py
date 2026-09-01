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
        # D_d es obligatorio: depende del espectro del emplazamiento y ya no
        # se sintetiza suponiendo S_a = 0.4g.
        props = iso.bilinear_for(W=2.0e6, target_period=2.5,
                                 design_displacement=0.25)
        assert props.period_eff == 2.5
        assert props.Q_d == pytest.approx(0.05 * 2.0e6)
        assert props.K_eff > 0
        # damping_eff es None cuando no es calculable; aqui D_d > D_y, luego
        # tiene valor y debe caer en el rango fisico de un LRB.
        assert props.damping_eff is not None
        assert 0.0 <= props.damping_eff <= 0.35

        # CONVENIO LRB: G*A/T_r es la rigidez POST-fluencia (caucho); la
        # inicial la aporta el nucleo de plomo y es mayor.
        K_caucho = iso.geometry.horizontal_stiffness
        assert props.K_initial > K_caucho
        assert props.K_initial == pytest.approx(
            K_caucho / iso.post_yield_ratio, rel=1e-12)
        D_y = props.Q_d / (props.K_initial - K_caucho)
        assert 0.005 <= D_y <= 0.025, (
            f'D_y = {D_y*1000:.1f} mm fuera del rango de fluencia del plomo '
            f'(5-25 mm); con el convenio invertido salian 55 mm')

    def test_etabs_dict_keys(self):
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8,
                                  total_rubber_height=0.20)
        d = iso.etabs_link_properties(W=2.0e6, target_period=2.5,
                                     design_displacement=0.25)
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
