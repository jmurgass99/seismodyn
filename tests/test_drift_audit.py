"""Tests para la auditoría de derivas (drift_audit.py)."""
from __future__ import annotations
from types import SimpleNamespace

import pytest

from seismodyn.analysis.drift_audit import (
    StoryDriftAuditor,
    DriftStoreyData,
    StoryDriftResult,
)


def test_pure_mathematical_drift_audit():
    # 3 niveles: 3m, 6m, 9m
    # Desplazamientos crecientes
    storeys = [
        DriftStoreyData("Nivel 1", 3.0, 0.005, 0.002),
        DriftStoreyData("Nivel 2", 6.0, 0.012, 0.005),
        DriftStoreyData("Nivel 3", 9.0, 0.020, 0.009),
    ]
    
    auditor = StoryDriftAuditor(R_factor=5.0, limit=0.015)
    results = auditor.audit_storey_drifts(storeys)
    
    assert len(results) == 3
    # Nivel 1: dx = 0.005, dh = 3.0 => drift_x = 0.005/3 * 5 = 0.0083
    assert results[0].inelastic_drift_x == pytest.approx(0.00833, abs=1e-4)
    assert results[0].ok is True
    
    # Nivel 2: dx = 0.007, dh = 3.0 => drift_x = 0.007/3 * 5 = 0.0116
    assert results[1].inelastic_drift_x == pytest.approx(0.01167, abs=1e-4)
    assert results[1].ok is True
    
    # Nivel 3: dx = 0.008, dh = 3.0 => drift_x = 0.008/3 * 5 = 0.0133
    assert results[2].inelastic_drift_x == pytest.approx(0.01333, abs=1e-4)
    assert results[2].ok is True


def test_drift_audit_failures():
    # Desplazamiento extremo en nivel 2 para forzar falla de deriva
    storeys = [
        DriftStoreyData("Nivel 1", 3.0, 0.002, 0.001),
        DriftStoreyData("Nivel 2", 6.0, 0.020, 0.005), # Salto brusco (1.8cm en 3m)
    ]
    
    # R=5.0, limit=0.010 (1.0% NSR-10)
    # Entre Nivel 1 y 2: dx = 0.018, dh = 3.0 => inelastic_drift = 0.018/3 * 5 = 0.030 (3.0% > 1.0%)
    auditor = StoryDriftAuditor(R_factor=5.0, limit=0.010)
    results = auditor.audit_storey_drifts(storeys)
    
    assert results[0].ok is True
    assert results[1].ok is False
    assert results[1].max_drift_ratio == pytest.approx(0.030)


def test_combinacion_xy_segun_irregularidad():
    """A.6.3.1.1: mayor dirección; A.6.3.1.2 (1aP/1bP): raíz de suma de cuadrados."""
    piso = [DriftStoreyData("N1", 3.0, 0.024, 0.018)]          # 0,8 % y 0,6 %
    regular = StoryDriftAuditor(R_factor=1.0).audit_storey_drifts(piso)[0]
    irregular = StoryDriftAuditor(R_factor=1.0, torsional_irregularity=True).audit_storey_drifts(piso)[0]
    assert regular.max_drift_ratio == pytest.approx(0.008)
    assert irregular.max_drift_ratio == pytest.approx(0.010)


class _FakeSap:
    """SapModel con las firmas y el orden de retorno del Ejemplo 7 (Python) de CSI."""

    COORDS = {"10": (2.0, 1.0, 4.0), "20": (2.0, 1.0, 7.0), "99": (5.0, 1.0, 7.0),
              "0": (2.0, 1.0, 1.0)}
    DISPL = {("SX", "10"): (0.011, 0.9), ("SX", "20"): (0.019, 0.9),
             ("SY", "10"): (0.9, -0.004), ("SY", "20"): (0.9, -0.013),
             ("SX", "0"): (0.0, 0.0), ("SY", "0"): (0.0, 0.0),
             ("NULO", "0"): (0.0, 0.0), ("NULO", "10"): (0.0, 0.5), ("NULO", "20"): (0.0, 0.5)}

    def __init__(self, n=1, step_type=None, ret=0, axes=None, status=None, displ=None):
        self.n, self.step_type, self.ret = n, step_type, ret
        self.units, self.case = 6, None
        axes, self.displ = axes or {}, {**self.DISPL, **(displ or {})}
        cases = {"SX": 4, "SY": 4, "NULO": 4, **(status or {})}
        self.PointObj = SimpleNamespace(
            GetCoordCartesian=lambda name, x, y, z: [*self.COORDS[name], 0],
            GetLocalAxes=lambda name, a, b, c, adv: [*axes.get(name, (0.0, 0.0, 0.0, False)), 0])
        self.LoadCases = SimpleNamespace(GetNameList=lambda n, names: [len(cases), tuple(cases), 0])
        self.RespCombo = SimpleNamespace(GetNameList=lambda n, names: [1, ("COMB",), 0])
        self.Analyze = SimpleNamespace(
            GetCaseStatus=lambda n, names, st: [len(cases), tuple(cases), tuple(cases.values()), 0])
        self.Results = SimpleNamespace(
            Setup=SimpleNamespace(DeselectAllCasesAndCombosForOutput=self._deselect,
                                  SetCaseSelectedForOutput=self._select),
            JointDispl=self._joint_displ)

    @property
    def SapModel(self):
        return self

    def GetPresentUnits(self):
        return self.units

    def SetPresentUnits(self, u):
        self.units = u
        return 0

    def _deselect(self):
        self.case = None
        return 0

    def _select(self, case):
        self.case = case
        return 0

    def _joint_displ(self, name, item_type, *placeholders):
        assert self.units == 10 and item_type == 0 and len(placeholders) == 12
        u1, u2 = self.displ[self.case, name]
        n, z = self.n, [0.0] * self.n
        return [n, [name] * n, [name] * n, [self.case] * n, [self.step_type] * n, z,
                [u1] * n, [u2] * n, z, z, z, z, self.ret]


_KW = dict(load_case_x="SX", load_case_y="SY", base_joint="0")


def test_sap2000_lee_los_desplazamientos_del_modelo():
    sap = _FakeSap()
    pisos = StoryDriftAuditor().extract_from_sap2000(sap, joints=["20", "10"], **_KW)
    assert [(p.storey_name, p.height_m, p.disp_x_elastic_m, p.disp_y_elastic_m) for p in pisos] == [
        ("Piso_10", 3.0, 0.011, -0.004), ("Piso_20", 6.0, 0.019, -0.013)]
    assert sap.units == 6                                        # unidades del usuario restauradas
    res = StoryDriftAuditor(R_factor=1.0).audit_storey_drifts(pisos)
    assert res[1].elastic_drift_x == pytest.approx(0.008 / 3)
    assert res[1].elastic_drift_y == pytest.approx(0.009 / 3)


@pytest.mark.parametrize("sap, exc", [
    (_FakeSap(n=0), RuntimeError), (_FakeSap(ret=1), RuntimeError),
    (_FakeSap(n=2, step_type="Step"), ValueError), (_FakeSap(step_type="Max"), ValueError)])
def test_sap2000_rechaza_resultados_no_validos(sap, exc):
    with pytest.raises(exc):
        StoryDriftAuditor().extract_from_sap2000(sap, joints=["10", "20"], **_KW)
    assert sap.units == 6


def test_sap2000_mide_respecto_al_nudo_de_la_base():
    # Base sobre resortes que se mueve 3 mm en X: la deriva del primer piso es (11 − 3)/3000.
    sap = _FakeSap(displ={("SX", "0"): (0.003, 0.0)})
    pisos = StoryDriftAuditor().extract_from_sap2000(sap, joints=["10", "20"], **_KW)
    assert [p.disp_x_elastic_m for p in pisos] == pytest.approx([0.008, 0.016])


@pytest.mark.parametrize("axes", [(30.0, 0.0, 0.0, False), (0.0, 0.0, 0.0, True)])
def test_sap2000_rechaza_nudos_girados(axes):
    sap = _FakeSap(axes={"20": axes})
    with pytest.raises(ValueError, match="nudo 20 tiene ejes locales girados"):
        StoryDriftAuditor().extract_from_sap2000(sap, joints=["10", "20"], **_KW)
    assert sap.units == 6


@pytest.mark.parametrize("case, exc, msg", [
    ("COMB", ValueError, "es una combinación"), ("NADA", ValueError, "no existe"),
    ("SIN_RUN", RuntimeError, "no está analizado"), ("NULO", ValueError, "no produce desplazamiento U1")])
def test_sap2000_explica_por_que_no_sirve_el_caso(case, exc, msg):
    sap = _FakeSap(status={"SIN_RUN": 1})
    with pytest.raises(exc, match=msg):
        StoryDriftAuditor().extract_from_sap2000(sap, joints=["10", "20"], **{**_KW, "load_case_x": case})
    assert sap.units == 6


def test_sap2000_rechaza_nudos_por_debajo_de_la_base():
    with pytest.raises(ValueError, match="por encima de la base"):
        StoryDriftAuditor().extract_from_sap2000(
            _FakeSap(), joints=["0", "20"], **{**_KW, "base_joint": "10"})


@pytest.mark.parametrize("joints", [[], ["10", "10"], ["10", "99"], ["0", "10"]])
def test_sap2000_rechaza_nudos_que_no_forman_una_vertical(joints):
    with pytest.raises(ValueError):
        StoryDriftAuditor().extract_from_sap2000(_FakeSap(), joints=joints, **_KW)
