"""Tests del modulo dynamicsjm.memos (DDBD)."""
from __future__ import annotations
import pytest

handcalcs = pytest.importorskip("handcalcs")

from dynamicsjm.memos import ddbd_4story_memo


def _hw2_case():
    return dict(
        masses_kg=(117600., 116700., 116700., 102400.),
        deltas_mm=(70., 130., 190., 250.),
        heights_m=(3.5, 6.5, 9.5, 12.5),
        mu_target=3.0,
        T_e_s=1.5,
    )


def test_ddbd_memo_basic():
    latex, res = ddbd_4story_memo(**_hw2_case())
    assert res.Vb_kN > 0
    assert res.Te_s > 0
    assert res.Me_t > 0
    assert res.delta_d_mm > 0
    assert res.xi_eq_pct > 5.0  # ductilidad > 1 -> xi > 5%
    assert "\\" in latex


def test_ddbd_memo_higher_ductility_higher_damping():
    c = _hw2_case()
    c1 = dict(c); c1["mu_target"] = 2.0
    c2 = dict(c); c2["mu_target"] = 4.0
    _, r1 = ddbd_4story_memo(**c1)
    _, r2 = ddbd_4story_memo(**c2)
    assert r2.xi_eq_pct > r1.xi_eq_pct


def test_ddbd_memo_invalid_inputs():
    c = _hw2_case()
    with pytest.raises(ValueError):
        ddbd_4story_memo(masses_kg=(100., 100.), deltas_mm=c["deltas_mm"],
                            heights_m=c["heights_m"], mu_target=3.0, T_e_s=1.5)
    with pytest.raises(ValueError):
        ddbd_4story_memo(**{**c, "mu_target": 0.5})
    with pytest.raises(ValueError):
        ddbd_4story_memo(**{**c, "T_e_s": -1.0})


def test_ddbd_memo_Me_less_than_total_mass():
    _, res = ddbd_4story_memo(**_hw2_case())
    total_t = sum((117600., 116700., 116700., 102400.)) / 1000
    assert 0 < res.Me_t < total_t
