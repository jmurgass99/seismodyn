"""Servicios de análisis dinámico."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np


@dataclass(frozen=True)
class ShearBuildingInput:
    """Definición de edificio cortante para análisis modal/dinámico."""
    n_stories: int
    mass_per_floor: Union[float, Sequence[float]]
    stiffness_per_floor: Union[float, Sequence[float]]
    damping_ratio: float = 0.05


@dataclass(frozen=True)
class ModalSummary:
    periods: list[float]
    omegas: list[float]
    meff_percentage: list[float]
    shapes: list[list[float]]
    total_mass: float


@dataclass(frozen=True)
class IDAResultSummary:
    """Resultado por record de un Incremental Dynamic Analysis."""
    pga_steps: list[float]
    drift_max: list[float]
    collapsed: list[bool]
    record_name: str = ""


def _build(inp: ShearBuildingInput):
    """Helper: construye el ShearBuilding."""
    from dynamicsjm.systems.generators import BuildingGenerator
    return BuildingGenerator.create_shear_building(
        n_stories=inp.n_stories,
        mass_per_floor=inp.mass_per_floor,
        stiffness_per_floor=inp.stiffness_per_floor,
        damping_ratio=inp.damping_ratio,
    )


def compute_modal(inp: ShearBuildingInput) -> ModalSummary:
    """Análisis modal del edificio cortante."""
    building = _build(inp)
    modal = building.compute_modal_properties()
    return ModalSummary(
        periods=modal["periods"].tolist(),
        omegas=modal["omegas"].tolist(),
        meff_percentage=modal["meff_percentage"].tolist(),
        shapes=modal["phi"].T.tolist(),
        total_mass=float(modal["total_mass"]),
    )


def run_ida(inp: ShearBuildingInput, record_accel: np.ndarray, dt: float,
              pga_steps: Sequence[float], *, parallel: bool = True,
              n_workers: int | None = None) -> IDAResultSummary:
    """Ejecuta un IDA serial o paralelo y devuelve solo el summary picklable."""
    from dynamicsjm.analysis.ida import IncrementalDynamicAnalysis
    building = _build(inp)
    ida = IncrementalDynamicAnalysis(building, record_accel=record_accel, dt=dt)
    if parallel:
        raw = ida.run_parallel(list(pga_steps), n_workers=n_workers)
    else:
        # `run` devuelve un dict con steps/pga_array/drift_array; lo
        # normalizamos a la misma forma list-of-dict que run_parallel.
        d = ida.run(list(pga_steps))
        raw = []
        for step, pga, drift in zip(d["steps"], d["pga_array"], d["drift_array"]):
            raw.append({
                "pga": float(pga),
                "drift_max": float(drift),
                "collapsed": bool(drift > 0.04),
            })
    pgas: list[float] = []
    drifts: list[float] = []
    collapsed: list[bool] = []
    for r in raw:
        pgas.append(float(r.get("pga", 0.0)))
        drifts.append(float(r.get("drift_max", 0.0)))
        collapsed.append(bool(r.get("collapsed", False)))
    return IDAResultSummary(pga_steps=pgas, drift_max=drifts,
                              collapsed=collapsed)
