"""Tests del bridge SAP->pushover con mock COM."""
from __future__ import annotations
from types import SimpleNamespace
import pytest

from dynamicsjm.integration.fastsap_pushover import extract_pushover_curve


def _make_mock_sap(n_steps=20, fail_case=None):
    """Mock SAP con N steps de pushover monotono."""
    displ = tuple(0.005 * i for i in range(n_steps))   # 0..0.095 m
    react = tuple(200e3 + 30e3 * i if i < 10 else 500e3 + 5e3 * (i - 10)
                  for i in range(n_steps))
    zeros = tuple(0.0 for _ in range(n_steps))

    class _Setup:
        @staticmethod
        def DeselectAllCasesAndCombosForOutput(): return 0
        @staticmethod
        def SetCaseSelectedForOutput(case):
            return 1 if case == fail_case else 0

    class _Results:
        Setup = _Setup
        @staticmethod
        def JointDispl(joint, item_type=0):
            return (n_steps, [joint]*n_steps, [joint]*n_steps,
                    ["PUSH"]*n_steps, ["Step"]*n_steps, list(range(n_steps)),
                    list(displ), list(zeros), list(zeros),
                    list(zeros), list(zeros), list(zeros))
        @staticmethod
        def BaseReact():
            return (n_steps, ["PUSH"]*n_steps, ["Step"]*n_steps,
                    list(range(n_steps)), [0.0]*n_steps,
                    [-r for r in react], list(zeros), list(zeros),
                    list(zeros), list(zeros), list(zeros),
                    0.0, 0.0, 0.0)

    class _SapModel:
        Results = _Results

    return SimpleNamespace(SapModel=_SapModel)


def test_extract_pushover_curve_basic():
    sap = _make_mock_sap(n_steps=15)
    res = extract_pushover_curve(sap, load_case="PUSH_X",
                                     control_joint="ROOF", direction="U1")
    assert res.n_steps == 15
    assert res.curve.displacements_m[0] == 0.0
    assert res.curve.base_shears_N[-1] > res.curve.base_shears_N[0]


def test_extract_pushover_curve_invalid_direction():
    sap = _make_mock_sap()
    with pytest.raises(ValueError):
        extract_pushover_curve(sap, load_case="PUSH", control_joint="J",
                                  direction="UX")


def test_extract_pushover_curve_failed_case():
    sap = _make_mock_sap(fail_case="BAD")
    with pytest.raises(RuntimeError, match="SetCaseSelectedForOutput"):
        extract_pushover_curve(sap, load_case="BAD", control_joint="J")


def test_extract_pushover_curve_feeds_n2():
    """End-to-end: curva extraida -> analyze_pushover_n2 corre sin errores."""
    from dynamicsjm.analysis.pushover import PushoverN2Input, analyze_pushover_n2

    def Sa(T):
        return 3.0 if T < 0.6 else 3.0 * 0.6 / max(T, 1e-6)

    sap = _make_mock_sap(n_steps=20)
    ext = extract_pushover_curve(sap, load_case="PUSH", control_joint="ROOF")
    res = analyze_pushover_n2(PushoverN2Input(
        capacity_curve=ext.curve,
        mode_shape=(0.25, 0.50, 0.75, 1.00),
        masses=(100e3,)*4,
        Sa_spectrum=Sa, Tc=0.6,
    ))
    assert res.sdof.T_star > 0
    assert res.d_t > 0
