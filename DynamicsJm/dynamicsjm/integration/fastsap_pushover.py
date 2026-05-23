"""Bridge dynamicsjm <-> fastsap: extrae curva pushover desde SAP2000 OAPI.

Asume que el modelo SAP ya tiene un load case nonlinear static pushover
ejecutado. Lee desplazamientos del joint de control + cortante basal.

Uso tipico:
    from fastsap.client import SapClient
    from dynamicsjm.integration.fastsap_pushover import extract_pushover_curve

    sap = SapClient.connect()
    curve = extract_pushover_curve(sap, load_case="PUSH_X",
                                       control_joint="ROOF_CTRL")
    # curve: CapacityCurve, listo para analyze_pushover_n2
"""
from __future__ import annotations
import logging
from dataclasses import dataclass

from ..analysis.pushover import CapacityCurve

log = logging.getLogger("dynamicsjm.fastsap_pushover")


@dataclass(frozen=True)
class PushoverExtractionResult:
    curve: CapacityCurve
    load_case: str
    control_joint: str
    n_steps: int
    notes: list[str]


def extract_pushover_curve(sap, *, load_case: str,
                              control_joint: str,
                              direction: str = "U1") -> PushoverExtractionResult:
    """Extrae curva V_b vs Delta_top desde SAP2000 OAPI.

    Args:
        sap: cliente con .SapModel (fastsap.SapClient o equivalente).
        load_case: nombre del load case nonlinear static pushover.
        control_joint: nombre del joint de control (tipicamente roof).
        direction: 'U1' | 'U2' | 'U3' (componente de desplazamiento).

    Returns:
        PushoverExtractionResult con la curva monotona creciente.

    Raises:
        RuntimeError si el load case no existe o no tiene resultados.
        ValueError si direction no es U1|U2|U3.
    """
    if direction not in ("U1", "U2", "U3"):
        raise ValueError(f"direction debe ser U1|U2|U3, recibido {direction}")

    sm = sap.SapModel
    notes: list[str] = []

    # Seleccionar el load case para resultados
    ret = sm.Results.Setup.DeselectAllCasesAndCombosForOutput()
    if ret != 0:
        log.warning("DeselectAll devolvio %s", ret)
    ret = sm.Results.Setup.SetCaseSelectedForOutput(load_case)
    if ret != 0:
        raise RuntimeError(f"SetCaseSelectedForOutput({load_case}) devolvio {ret}")

    # Resultados de desplazamiento del joint de control (multi-step)
    try:
        out = sm.Results.JointDispl(control_joint, 0)
    except Exception as exc:
        raise RuntimeError(f"JointDispl({control_joint}) fallo: {exc}") from exc

    n = int(out[0]) if isinstance(out, tuple) else 0
    if n == 0:
        raise RuntimeError(f"Sin resultados de desplazamiento para {control_joint}")

    u1 = list(out[6]); u2 = list(out[7]); u3 = list(out[8])
    disp_map = {"U1": u1, "U2": u2, "U3": u3}
    displacements = disp_map[direction]

    # Cortante basal (Base Reactions multi-step)
    try:
        br = sm.Results.BaseReact()
    except Exception as exc:
        raise RuntimeError(f"BaseReact fallo: {exc}") from exc

    n_br = int(br[0]) if isinstance(br, tuple) else 0
    if n_br == 0:
        raise RuntimeError(f"Sin BaseReact para {load_case}")

    f1 = list(br[5]); f2 = list(br[6]); f3 = list(br[7])
    react_map = {"U1": f1, "U2": f2, "U3": f3}
    base_shears = [abs(v) for v in react_map[direction]]

    if len(displacements) != len(base_shears):
        notes.append(f"longitudes distintas: displ={len(displacements)}, "
                     f"react={len(base_shears)}; truncando a min")
        n_use = min(len(displacements), len(base_shears))
        displacements = displacements[:n_use]
        base_shears = base_shears[:n_use]

    # Forzar monotonia (eliminar puntos no crecientes que rompen CapacityCurve)
    d_clean = [displacements[0]]; F_clean = [base_shears[0]]
    for i in range(1, len(displacements)):
        if displacements[i] > d_clean[-1]:
            d_clean.append(displacements[i])
            F_clean.append(base_shears[i])
        else:
            notes.append(f"step {i}: Delta no creciente, descartado")

    curve = CapacityCurve(
        displacements_m=tuple(d_clean),
        base_shears_N=tuple(F_clean),
    )
    notes.append(f"Extraidos {len(d_clean)}/{n} steps validos")
    notes.append(f"Delta_max = {d_clean[-1]*1000:.1f} mm, V_max = {F_clean[-1]/1e3:.1f} kN")
    return PushoverExtractionResult(
        curve=curve, load_case=load_case, control_joint=control_joint,
        n_steps=len(d_clean), notes=notes,
    )
