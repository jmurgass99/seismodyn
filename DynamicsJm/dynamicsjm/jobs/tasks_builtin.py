"""Tasks built-in para DynamicsJm."""
from __future__ import annotations
from typing import Callable

from .queue import register_task
from .models import ProgressUpdate


@register_task("compute_modal")
def task_modal(payload: dict, *, report_progress: Callable) -> dict:
    from dynamicsjm.services.analysis import compute_modal, ShearBuildingInput
    report_progress(ProgressUpdate(0.2, "Construyendo edificio..."))
    inp = ShearBuildingInput(**payload)
    res = compute_modal(inp)
    return {
        "periods": res.periods,
        "omegas": res.omegas,
        "meff_percentage": res.meff_percentage,
        "shapes": res.shapes,
        "total_mass": res.total_mass,
    }


@register_task("run_ida")
def task_ida(payload: dict, *, report_progress: Callable) -> dict:
    import numpy as np
    from dynamicsjm.services.analysis import run_ida, ShearBuildingInput
    report_progress(ProgressUpdate(0.1, "Cargando record..."))
    inp = ShearBuildingInput(
        n_stories=payload["n_stories"],
        mass_per_floor=payload["mass_per_floor"],
        stiffness_per_floor=payload["stiffness_per_floor"],
        damping_ratio=payload.get("damping_ratio", 0.05),
    )
    record = np.array(payload["record_accel"])
    dt = float(payload["dt"])
    pga_steps = list(payload.get("pga_steps", [0.5, 1.0, 1.5]))
    report_progress(ProgressUpdate(0.3, "Ejecutando IDA paralelo..."))
    res = run_ida(inp, record, dt, pga_steps,
                   parallel=bool(payload.get("parallel", True)))
    return {
        "pga_steps": res.pga_steps,
        "drift_max": res.drift_max,
        "collapsed": res.collapsed,
    }
