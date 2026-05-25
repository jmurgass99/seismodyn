"""Suite 8.1 — Respuesta transitoria SDOF a acelerogramas reales (Newmark-Beta).

Lee un registro de aceleración del terreno (archivo `.m` de MATLAB con bloque
``Ag=[ t  a_g ]`` o CSV de dos columnas), construye la fuerza efectiva de
excitación sísmica  p(t) = −m·a_g(t)  y resuelve la ecuación de movimiento

    m·ü + c·u̇ + k·u = −m·a_g(t)

con el integrador Newmark-Beta ya existente en `solvers.direct`. La
aceleración del registro se expresa en *g* y se convierte a m/s² con `g`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dynamicsjm.solvers.direct import DirectSolver
from dynamicsjm.systems.sdof import SDOFSystem

G_DEFAULT = 9.81  # m/s²


@dataclass
class AccelRecord:
    t: np.ndarray       # tiempo (s)
    a_g: np.ndarray     # aceleración del terreno (en unidades de g)
    name: str = ""

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0])

    @property
    def pga_g(self) -> float:
        return float(np.max(np.abs(self.a_g)))


@dataclass
class TransientResult:
    t: np.ndarray
    u: np.ndarray       # desplazamiento relativo (m)
    v: np.ndarray       # velocidad relativa (m/s)
    a: np.ndarray       # aceleración relativa (m/s²)

    @property
    def peak_disp(self) -> float:
        return float(np.max(np.abs(self.u)))

    @property
    def peak_vel(self) -> float:
        return float(np.max(np.abs(self.v)))


_PAIR = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def parse_accelerogram(path) -> AccelRecord:
    """Lee un acelerograma `.m` (bloque ``Ag=[...]``) o CSV de dos columnas."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    rows: list[tuple[float, float]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%") or s.startswith("#"):
            continue
        if "=" in s or s.startswith("Ag") or s.startswith("["):
            continue
        s = s.strip().rstrip(";").rstrip("]").strip()
        if not s:
            continue
        nums = _PAIR.findall(s.replace(",", " ") if "\t" not in s and "," in s else s)
        # CSV usa comas; MATLAB usa tab/espacios
        if "," in line and "\t" not in line:
            nums = _PAIR.findall(line)
        if len(nums) >= 2:
            try:
                rows.append((float(nums[0]), float(nums[1])))
            except ValueError:
                continue
    if len(rows) < 2:
        raise ValueError(f"No se pudieron leer pares (t, a_g) de {path}")
    arr = np.array(rows, dtype=float)
    return AccelRecord(t=arr[:, 0], a_g=arr[:, 1], name=path.stem)


def newmark_sdof_response(
    record: AccelRecord,
    system: SDOFSystem,
    g: float = G_DEFAULT,
    gamma: float = 0.5,
    beta: float = 0.25,
) -> TransientResult:
    """Respuesta SDOF a la excitación sísmica del registro (Newmark-Beta)."""
    t = np.asarray(record.t, dtype=float)
    ag = np.asarray(record.a_g, dtype=float) * g     # m/s²
    F = -system.mass * ag                            # fuerza efectiva
    u, v, a = DirectSolver.newmark_beta(system, t, F, gamma=gamma, beta=beta)
    return TransientResult(t=t, u=u, v=v, a=a)
