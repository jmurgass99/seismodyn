"""Static condensation de grados de libertad (Guyan reduction).

Para sistemas con DOFs translacionales (interés sísmico) y rotacionales (junta),
condensar las rotaciones reduce el problema dinámico sin perder precisión
significativa (asumiendo masas despreciables en DOFs rotacionales).

    K_full = [[K_uu, K_ut],
              [K_tu, K_tt]]
    K_red  = K_uu - K_ut @ inv(K_tt) @ K_tu

Basado en el método aplicado en HW2 del estudiante (Eigenvalues.py).
"""
from __future__ import annotations
import logging
import numpy as np

log = logging.getLogger("dynamicsjm.condensation")


def static_condensation(K_full: np.ndarray,
                        keep_dofs: list[int],
                        condense_dofs: list[int]) -> np.ndarray:
    """Reduce K_full eliminando los DOFs en `condense_dofs`.

    Args:
        K_full: matriz de rigidez (n × n).
        keep_dofs: índices de DOFs a conservar (translacionales).
        condense_dofs: índices a condensar (rotacionales, sin masa).

    Returns:
        K_red: matriz reducida (n_keep × n_keep).

    Raises:
        ValueError si los índices no cubren el rango [0, n).
    """
    n = K_full.shape[0]
    if set(keep_dofs) | set(condense_dofs) != set(range(n)):
        raise ValueError(
            "keep_dofs ∪ condense_dofs debe cubrir todos los DOFs de K_full"
        )
    Kuu = K_full[np.ix_(keep_dofs, keep_dofs)]
    Kut = K_full[np.ix_(keep_dofs, condense_dofs)]
    Ktu = K_full[np.ix_(condense_dofs, keep_dofs)]
    Ktt = K_full[np.ix_(condense_dofs, condense_dofs)]
    K_red = Kuu - Kut @ np.linalg.inv(Ktt) @ Ktu
    log.debug("static_condensation: %d → %d DOFs", n, len(keep_dofs))
    return K_red


def condense_mass_lumped(M_full: np.ndarray,
                         keep_dofs: list[int]) -> np.ndarray:
    """Para masas lumped: simplemente extrae las filas/columnas a conservar."""
    return M_full[np.ix_(keep_dofs, keep_dofs)]
