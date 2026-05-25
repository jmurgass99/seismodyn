"""Tests para la auditoría de derivas (drift_audit.py)."""
from __future__ import annotations
import sys
from unittest.mock import MagicMock
import pytest

from dynamicsjm.analysis.drift_audit import (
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


def test_oapi_extraction_mocked():
    # Mockear el cliente SAP2000
    sap = MagicMock()
    model = sap.SapModel
    model.PointObj.GetNameList.return_value = (0, 2, ["1", "2"])
    model.PointObj.GetCoordCartesian.side_effect = [
        (0.0, 0.0, 3.0, 0),
        (0.0, 0.0, 6.0, 0)
    ]
    
    auditor = StoryDriftAuditor()
    storeys = auditor.extract_from_sap2000(sap)
    
    assert len(storeys) == 2
    assert storeys[0].storey_name == "Piso_1"
    assert storeys[0].height_m == 3.0
    assert storeys[1].storey_name == "Piso_2"
    assert storeys[1].height_m == 6.0
