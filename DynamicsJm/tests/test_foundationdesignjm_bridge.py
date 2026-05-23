"""Tests del bridge dynamicsjm -> foundationdesignjm."""
from __future__ import annotations
import pytest

from dynamicsjm.integration.foundationdesignjm_bridge import (
    SupportReaction, FootingGeometry,
    verify_foundations_vs_reactions,
)


def _typical_footing(sid="S1", B=2.0, L=2.0, phi=30.0, c=10.0):
    return FootingGeometry(
        support_id=sid, B_m=B, L_m=L, D_f_m=1.5,
        gamma_soil_kN_m3=19.0, cohesion_kPa=c, phi_deg=phi, gamma_R=1.4,
    )


def test_safe_centered_load():
    feet = [_typical_footing("S1", B=2.0, L=2.0)]
    react = [SupportReaction("S1", Fz_kN=500.0, analysis_label="pushover")]
    rep = verify_foundations_vs_reactions(feet, react)
    assert rep.n_total == 1
    assert rep.n_safe == 1
    assert rep.rows[0].utilization_ratio < 1.0


def test_excessive_load_unsafe():
    feet = [_typical_footing("S1", B=1.5, L=1.5, phi=25.0, c=0.0)]
    react = [SupportReaction("S1", Fz_kN=2000.0)]
    rep = verify_foundations_vs_reactions(feet, react)
    assert rep.n_unsafe == 1
    assert rep.rows[0].utilization_ratio > 1.0


def test_eccentricity_violation_detected():
    """Momento grande genera e > B/6 (tension en zapata)."""
    feet = [_typical_footing("S1", B=2.0, L=2.0)]
    react = [SupportReaction("S1", Fz_kN=500.0, My_kNm=400.0)]  # e = 0.8 m > 2/6 = 0.33
    rep = verify_foundations_vs_reactions(feet, react)
    assert rep.n_eccentricity_violations == 1
    assert not rep.rows[0].eccentricity_OK


def test_multiple_supports_critical_identified():
    feet = [_typical_footing(s) for s in ("S1", "S2", "S3")]
    react = [
        SupportReaction("S1", Fz_kN=500.0),
        SupportReaction("S2", Fz_kN=800.0),
        SupportReaction("S3", Fz_kN=1500.0),  # critico
    ]
    rep = verify_foundations_vs_reactions(feet, react)
    assert rep.critical_support == "S3"


def test_unknown_support_id_raises():
    feet = [_typical_footing("S1")]
    react = [SupportReaction("UNKNOWN", Fz_kN=500.0)]
    with pytest.raises(ValueError, match="UNKNOWN"):
        verify_foundations_vs_reactions(feet, react)


def test_invalid_geometry_raises():
    feet = [FootingGeometry(support_id="S1", B_m=3.0, L_m=2.0, D_f_m=1.0,
                              gamma_soil_kN_m3=18.0, cohesion_kPa=0.0,
                              phi_deg=30.0, gamma_R=1.4)]  # L < B
    react = [SupportReaction("S1", Fz_kN=100.0)]
    with pytest.raises(ValueError, match="L < B"):
        verify_foundations_vs_reactions(feet, react)


def test_empty_inputs_raise():
    with pytest.raises(ValueError):
        verify_foundations_vs_reactions([], [SupportReaction("S1", 100)])
    with pytest.raises(ValueError):
        verify_foundations_vs_reactions([_typical_footing()], [])
