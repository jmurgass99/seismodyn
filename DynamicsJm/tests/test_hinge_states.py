"""Tests DJ-003: Hinge States parser vectorizado con pandas."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dynamicsjm.analysis.hinge_states import (
    HINGE_STATE_ORDER,
    hinge_max_states,
    hinge_summary,
    parse_hinge_states_vectorized,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _generate_hinge_data(
    n_hinges: int = 100,
    n_steps: int = 5,
    seed: int = 42,
) -> list[dict]:
    """Genera datos sinteticos de hinge states para testing."""
    rng = np.random.default_rng(seed)
    states = HINGE_STATE_ORDER
    rows: list[dict] = []
    for step in range(1, n_steps + 1):
        for h in range(n_hinges):
            # Probabilidad creciente de peores estados en steps mayores
            weights = np.array([10, 8, 5, 3, 2, 1, 0.5, 0.2], dtype=float)
            # Shift weights toward worse states as step grows
            weights = np.roll(weights, step)
            weights = weights / weights.sum()
            state = rng.choice(states, p=weights)
            rows.append({
                "frame_name": f"COL-{h // 10 + 1}",
                "hinge_id": f"H-{h}",
                "step": step,
                "state": state,
                "value": float(rng.uniform(0, 0.05)),
            })
    return rows


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestParseHingeStatesVectorized:
    def test_100_hinges_shape(self):
        data = _generate_hinge_data(n_hinges=100, n_steps=5)
        df = parse_hinge_states_vectorized(data)
        assert len(df) == 500  # 100 hinges * 5 steps
        assert set(df.columns) >= {"frame_name", "hinge_id", "step", "state", "value"}

    def test_dtypes(self):
        data = _generate_hinge_data(n_hinges=10, n_steps=2)
        df = parse_hinge_states_vectorized(data)
        assert isinstance(df["state"].dtype, pd.CategoricalDtype)
        assert df["state"].cat.ordered is True
        assert list(df["state"].cat.categories) == HINGE_STATE_ORDER
        assert df["step"].dtype == int
        assert df["value"].dtype == np.float64

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="vacio"):
            parse_hinge_states_vectorized([])

    def test_missing_column_raises(self):
        data = [{"frame_name": "X", "hinge_id": "H1", "step": 1, "value": 0.01}]
        with pytest.raises(ValueError, match="Faltan columnas"):
            parse_hinge_states_vectorized(data)

    def test_preserves_values(self):
        data = [
            {"frame_name": "B1", "hinge_id": "H1", "step": 1, "state": "IO", "value": 0.012},
            {"frame_name": "B1", "hinge_id": "H1", "step": 2, "state": "LS", "value": 0.025},
        ]
        df = parse_hinge_states_vectorized(data)
        assert df.iloc[0]["state"] == "IO"
        assert df.iloc[1]["value"] == pytest.approx(0.025)

    def test_categorical_ordering(self):
        """State ordering: A < B < IO < LS < CP < C < D < E."""
        data = [
            {"frame_name": "C1", "hinge_id": "H1", "step": 1, "state": "A", "value": 0.0},
            {"frame_name": "C1", "hinge_id": "H1", "step": 2, "state": "CP", "value": 0.03},
        ]
        df = parse_hinge_states_vectorized(data)
        assert df.iloc[0]["state"] < df.iloc[1]["state"]

    def test_extra_columns_preserved(self):
        data = [
            {"frame_name": "C1", "hinge_id": "H1", "step": 1,
             "state": "B", "value": 0.01, "floor": 3},
        ]
        df = parse_hinge_states_vectorized(data)
        assert "floor" in df.columns
        assert df.iloc[0]["floor"] == 3


class TestHingeSummary:
    def test_counts_match(self):
        data = _generate_hinge_data(n_hinges=100, n_steps=5)
        df = parse_hinge_states_vectorized(data)
        summary = hinge_summary(df)
        # Each step has exactly 100 hinges
        for step in range(1, 6):
            assert summary.loc[step].sum() == 100

    def test_all_state_columns(self):
        data = _generate_hinge_data(n_hinges=10, n_steps=1)
        df = parse_hinge_states_vectorized(data)
        summary = hinge_summary(df)
        assert list(summary.columns) == HINGE_STATE_ORDER

    def test_empty_df(self):
        data = _generate_hinge_data(n_hinges=10, n_steps=1)
        df = parse_hinge_states_vectorized(data)
        empty = df.iloc[:0]
        summary = hinge_summary(empty)
        assert summary.empty

    def test_single_state_concentration(self):
        """All hinges in state A => column A has all, rest zero."""
        data = [
            {"frame_name": f"C{i}", "hinge_id": f"H{i}", "step": 1,
             "state": "A", "value": 0.0}
            for i in range(20)
        ]
        df = parse_hinge_states_vectorized(data)
        summary = hinge_summary(df)
        assert summary.loc[1, "A"] == 20
        assert summary.loc[1, "B":].sum() == 0


class TestHingeMaxStates:
    def test_worst_state_correct(self):
        data = [
            {"frame_name": "C1", "hinge_id": "H1", "step": 1, "state": "A", "value": 0.0},
            {"frame_name": "C1", "hinge_id": "H1", "step": 2, "state": "IO", "value": 0.01},
            {"frame_name": "C1", "hinge_id": "H1", "step": 3, "state": "LS", "value": 0.02},
        ]
        df = parse_hinge_states_vectorized(data)
        worst = hinge_max_states(df)
        assert len(worst) == 1
        assert worst.iloc[0]["worst_state"] == "LS"

    def test_multiple_hinges(self):
        data = [
            {"frame_name": "C1", "hinge_id": "H1", "step": 1, "state": "B", "value": 0.005},
            {"frame_name": "C2", "hinge_id": "H2", "step": 1, "state": "CP", "value": 0.03},
        ]
        df = parse_hinge_states_vectorized(data)
        worst = hinge_max_states(df)
        assert len(worst) == 2


class TestConsistency100Hinges:
    """Verifica consistencia: parser + summary deben ser coherentes en 100 hinges."""

    def test_round_trip_consistency(self):
        data = _generate_hinge_data(n_hinges=100, n_steps=5)
        df = parse_hinge_states_vectorized(data)
        summary = hinge_summary(df)

        # Total count across all steps
        total_from_summary = summary.values.sum()
        assert total_from_summary == len(df)

        # Verificar que la suma por step es correcta
        for step in range(1, 6):
            step_df = df[df["step"] == step]
            step_summary = summary.loc[step]
            for state in HINGE_STATE_ORDER:
                expected = len(step_df[step_df["state"] == state])
                assert step_summary[state] == expected, (
                    f"Mismatch step={step}, state={state}: "
                    f"summary={step_summary[state]}, df={expected}"
                )
