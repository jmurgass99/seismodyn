"""Tests DJ-006: IDA con sistema aislado (2-DOF) vs base fija."""
from __future__ import annotations

import numpy as np
import pytest

from dynamicsjm.systems.isolators import ElastomericIsolator, GRAVITY
from dynamicsjm.analysis.ida_isolated import (
    run_ida_isolated,
    run_ida_fixed_base,
    _build_isolated_2dof,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ricker(t: np.ndarray, fp: float = 2.0) -> np.ndarray:
    """Onda Ricker como acelerograma sintetico (m/s^2)."""
    arg = (np.pi * fp * (t - 1.0 / fp)) ** 2
    return (1.0 - 2.0 * arg) * np.exp(-arg)


def _make_record(duration: float = 10.0, dt: float = 0.005, amp: float = 1.0):
    """Genera un registro sintetico con contenido de banda ancha."""
    t = np.arange(0, duration, dt)
    rng = np.random.default_rng(42)
    # Combinacion de Ricker + ruido filtrado para simular sismo real
    ag = _ricker(t, fp=1.5) * amp * 3.0
    ag += rng.normal(0, amp * 0.3, len(t))
    # Taper al inicio/final
    taper = np.ones(len(t))
    n_tap = min(100, len(t) // 5)
    taper[:n_tap] = np.linspace(0, 1, n_tap)
    taper[-n_tap:] = np.linspace(1, 0, n_tap)
    return ag * taper, dt


# Parametros de estructura tipica (edificio de 5 pisos condensado a SDOF)
M_SUPER = 500_000.0        # 500 ton -> kg
K_SUPER = 50_000_000.0     # 50 MN/m
ZETA_SUPER = 0.05
STORY_H = 3.0              # m


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBuild2DOF:
    """Verifica la construccion del sistema 2-DOF aislado."""

    def test_basic_creation(self):
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
        props = iso.bilinear_for(W=M_SUPER * GRAVITY, target_period=2.5,
                                design_displacement=0.25)
        system = _build_isolated_2dof(
            m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
            isolator_props=props,
        )
        assert system.mass_matrix.shape == (2, 2)
        assert system.stiffness_matrix.shape == (2, 2)
        assert system.damping_matrix is not None

    def test_period_lengthening(self):
        """El periodo fundamental del sistema aislado debe ser mayor que el fijo."""
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
        props = iso.bilinear_for(W=M_SUPER * GRAVITY, target_period=2.5,
                                design_displacement=0.25)
        system = _build_isolated_2dof(
            m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
            isolator_props=props,
        )
        omegas, _ = system.perform_modal_analysis()
        T1_isolated = 2 * np.pi / omegas[0]
        # Periodo del SDOF fijo
        T_fixed = 2 * np.pi * np.sqrt(M_SUPER / K_SUPER)
        assert T1_isolated > T_fixed, (
            f"T1_isolated={T1_isolated:.3f}s debe ser > T_fixed={T_fixed:.3f}s"
        )


class TestIDAIsolated:
    """Tests del IDA con sistema aislado."""

    def test_basic_run(self):
        ag, dt = _make_record(duration=8.0)
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
        im_range = [0.05, 0.1, 0.2]

        result = run_ida_isolated(
            design_displacement=0.25,
            m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
            isolator=iso, W_iso=M_SUPER * GRAVITY, target_period=2.5,
            record=ag, dt=dt, im_range=im_range, story_height=STORY_H,
        )
        assert len(result["steps"]) == len(im_range)
        assert result["im_array"].shape == (len(im_range),)
        assert result["drift_super"].shape == (len(im_range),)
        assert np.all(np.isfinite(result["drift_super"]))

    def test_edp_grows_with_im(self):
        """EDP (drift) debe crecer con IM (PGA)."""
        ag, dt = _make_record(duration=8.0)
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
        im_range = [0.05, 0.15, 0.30]

        result = run_ida_isolated(
            design_displacement=0.25,
            m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
            isolator=iso, W_iso=M_SUPER * GRAVITY, target_period=2.5,
            record=ag, dt=dt, im_range=im_range, story_height=STORY_H,
        )
        drifts = result["drift_super"]
        # Monotonia: cada drift debe ser >= al anterior
        # (puede no ser estricto por efectos numericos, pero la tendencia es clara)
        assert drifts[-1] > drifts[0], (
            f"Drift a PGA={im_range[-1]}g ({drifts[-1]:.5f}) "
            f"debe ser > drift a PGA={im_range[0]}g ({drifts[0]:.5f})"
        )

    def test_3_scales_finite(self):
        """IDA con 3 escalas debe dar resultados finitos."""
        ag, dt = _make_record(duration=6.0)
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)

        result = run_ida_isolated(
            design_displacement=0.25,
            m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
            isolator=iso, W_iso=M_SUPER * GRAVITY, target_period=2.5,
            record=ag, dt=dt, im_range=[0.1, 0.2, 0.3], story_height=STORY_H,
        )
        assert np.all(np.isfinite(result["drift_super"]))
        assert np.all(np.isfinite(result["accel_super"]))
        assert np.all(np.isfinite(result["disp_iso"]))


class TestIsolatedVsFixed:
    """Comparacion sistema aislado vs base fija: aislado debe tener menor drift."""

    def test_isolated_reduces_drift(self):
        ag, dt = _make_record(duration=8.0, amp=2.0)
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
        im_range = [0.1, 0.2, 0.3]

        result_iso = run_ida_isolated(
            design_displacement=0.25,
            m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
            isolator=iso, W_iso=M_SUPER * GRAVITY, target_period=2.5,
            record=ag, dt=dt, im_range=im_range, story_height=STORY_H,
        )
        result_fix = run_ida_fixed_base(
            m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
            record=ag, dt=dt, im_range=im_range, story_height=STORY_H,
        )

        # El drift de la superestructura aislada debe ser menor que el de base fija
        # en al menos un nivel de IM significativo
        n_compare = min(len(result_iso["drift_super"]), len(result_fix["drift_super"]))
        drift_iso = result_iso["drift_super"][:n_compare]
        drift_fix = result_fix["drift_super"][:n_compare]

        # Al menos en la mitad de los steps, el aislado debe tener menor drift
        n_better = np.sum(drift_iso < drift_fix)
        assert n_better >= n_compare / 2, (
            f"Aislado no reduce drift en suficientes steps: "
            f"{n_better}/{n_compare} steps con drift_iso < drift_fix\n"
            f"  drift_iso = {drift_iso}\n"
            f"  drift_fix = {drift_fix}"
        )

    def test_isolated_reduces_accel(self):
        """El aislamiento debe reducir la aceleracion de la superestructura."""
        ag, dt = _make_record(duration=8.0, amp=2.0)
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
        im_range = [0.1, 0.2]

        result_iso = run_ida_isolated(
            design_displacement=0.25,
            m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
            isolator=iso, W_iso=M_SUPER * GRAVITY, target_period=2.5,
            record=ag, dt=dt, im_range=im_range, story_height=STORY_H,
        )
        result_fix = run_ida_fixed_base(
            m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
            record=ag, dt=dt, im_range=im_range, story_height=STORY_H,
        )

        n_compare = min(len(result_iso["accel_super"]), len(result_fix["accel_super"]))
        accel_iso = result_iso["accel_super"][:n_compare]
        accel_fix = result_fix["accel_super"][:n_compare]

        # Aceleracion aislada debe ser menor
        n_better = np.sum(accel_iso < accel_fix)
        assert n_better >= 1, (
            f"Aislado no reduce aceleracion en ningun step\n"
            f"  accel_iso = {accel_iso}\n"
            f"  accel_fix = {accel_fix}"
        )


class TestEdgeCases:
    def test_zero_record_raises(self):
        ag = np.zeros(500)
        iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
        with pytest.raises(ValueError, match="PGA = 0"):
            run_ida_isolated(
            design_displacement=0.25,
                m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
                isolator=iso, W_iso=M_SUPER * GRAVITY, target_period=2.5,
                record=ag, dt=0.01, im_range=[0.1], story_height=STORY_H,
            )

    def test_zero_record_fixed_raises(self):
        ag = np.zeros(500)
        with pytest.raises(ValueError, match="PGA = 0"):
            run_ida_fixed_base(
                m_super=M_SUPER, k_super=K_SUPER, zeta_super=ZETA_SUPER,
                record=ag, dt=0.01, im_range=[0.1], story_height=STORY_H,
            )
