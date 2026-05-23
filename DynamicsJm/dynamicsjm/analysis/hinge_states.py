"""DJ-003: Parser vectorizado de Hinge States con pandas.

Convierte tablas de estados de rotulas plasticas (e.g. output de ETABS/SAP)
en un DataFrame pandas con columnas tipadas y categoricas para analisis
eficiente.

Columnas del DataFrame resultante:
    frame_name : str       -- nombre/ID del elemento
    hinge_id   : str       -- identificador de la rotula
    step       : int       -- paso de carga / step de pushover
    state      : Categorical  -- estado (A, B, IO, LS, CP, C, D, E)
    value      : float     -- valor numerico asociado (rotacion, drift, etc.)

Uso tipico:
    >>> from dynamicsjm.analysis.hinge_states import (
    ...     parse_hinge_states_vectorized, hinge_summary,
    ... )
    >>> df = parse_hinge_states_vectorized(table_data)
    >>> summary = hinge_summary(df)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# Orden canonico de estados de rotulas plasticas (ASCE 41 / FEMA 356)
HINGE_STATE_ORDER: list[str] = ["A", "B", "IO", "LS", "CP", "C", "D", "E"]


def parse_hinge_states_vectorized(
    table_data: list[dict[str, Any]],
) -> pd.DataFrame:
    """Convierte una lista de dicts de hinge states en un DataFrame optimizado.

    Cada dict debe tener al menos las keys:
        ``frame_name``, ``hinge_id``, ``step``, ``state``, ``value``

    Keys adicionales se ignoran (no se descartan, se mantienen como columnas
    extra).

    Args:
        table_data: lista de dicts -- tipicamente de un export CSV/JSON de
            SAP2000/ETABS o generado por pushover interno.

    Returns:
        pd.DataFrame con columnas tipadas:
            - ``state`` como ``pd.Categorical`` ordenada (A < B < ... < E)
            - ``step`` como int
            - ``value`` como float64

    Raises:
        ValueError: si ``table_data`` esta vacio o le faltan columnas requeridas.
    """
    if not table_data:
        raise ValueError("table_data esta vacio -- no hay datos de hinge states")

    required_cols = {"frame_name", "hinge_id", "step", "state", "value"}
    sample_keys = set(table_data[0].keys())
    missing = required_cols - sample_keys
    if missing:
        raise ValueError(
            f"Faltan columnas requeridas en table_data: {missing}"
        )

    # --- Construccion vectorizada ---
    df = pd.DataFrame(table_data)

    # Tipado eficiente
    df["state"] = pd.Categorical(
        df["state"],
        categories=HINGE_STATE_ORDER,
        ordered=True,
    )
    df["step"] = df["step"].astype(int)
    df["value"] = df["value"].astype(np.float64)
    df["frame_name"] = df["frame_name"].astype(str)
    df["hinge_id"] = df["hinge_id"].astype(str)

    return df


def hinge_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Resumen de conteo de hinge states por step y state.

    Args:
        df: DataFrame producido por :func:`parse_hinge_states_vectorized`.

    Returns:
        DataFrame pivotado con index=``step``, columnas=cada state
        (A, B, IO, ..., E), valores=conteo. Columnas con cero aparecen
        como 0 (no NaN).
    """
    if df.empty:
        return pd.DataFrame(columns=["step"] + HINGE_STATE_ORDER).set_index("step")

    counts = (
        df.groupby(["step", "state"], observed=False)
        .size()
        .unstack(fill_value=0)
    )
    # Asegurar todas las columnas de estado esten presentes
    for st in HINGE_STATE_ORDER:
        if st not in counts.columns:
            counts[st] = 0
    counts = counts[HINGE_STATE_ORDER]  # reordenar
    counts.index.name = "step"
    return counts


def hinge_max_states(df: pd.DataFrame) -> pd.DataFrame:
    """Para cada frame+hinge, el peor estado alcanzado en todos los steps.

    Returns:
        DataFrame con columnas ``frame_name``, ``hinge_id``, ``worst_state``,
        ``worst_value``.
    """
    if df.empty:
        return pd.DataFrame(
            columns=["frame_name", "hinge_id", "worst_state", "worst_value"]
        )

    idx = df.groupby(["frame_name", "hinge_id"])["state"].transform("max")
    worst = df[df["state"] == idx].copy()
    # En caso de empates en state, tomar el mayor value
    worst = (
        worst.sort_values("value", ascending=False)
        .drop_duplicates(subset=["frame_name", "hinge_id"], keep="first")
        .rename(columns={"state": "worst_state", "value": "worst_value"})
        [["frame_name", "hinge_id", "worst_state", "worst_value"]]
        .reset_index(drop=True)
    )
    return worst


__all__ = [
    "HINGE_STATE_ORDER",
    "parse_hinge_states_vectorized",
    "hinge_summary",
    "hinge_max_states",
]
