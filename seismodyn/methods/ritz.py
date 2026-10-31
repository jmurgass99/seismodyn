"""
Ritz-Rayleigh reduction for MDOF systems.

Given an MDOF system with mass M and stiffness K and a matrix R of trial
vectors (one per column), reduce to:
    M_hat = R^T M R
    K_hat = R^T K R
and solve the reduced eigenvalue problem K_hat phi = w^2 M_hat phi.

References: UPC Problems PDF, Ex.15(b), Ex.17.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import eigh
from typing import Sequence

from ..systems.mdof import MDOFSystem


class RitzRayleighReduction:
    def __init__(self, system: MDOFSystem, ritz_vectors: Sequence[np.ndarray]):
        self.system = system
        self.R = np.column_stack(ritz_vectors).astype(float)
        if self.R.shape[0] != system.mass_matrix.shape[0]:
            raise ValueError("Each Ritz vector must have length = number of DOFs.")
        self._validate()

    def _validate(self):
        from .. import log_review
        log_review(f"Ritz reduction with {self.R.shape[1]} trial vector(s).")

    def reduced_matrices(self):
        Mhat = self.R.T @ self.system.mass_matrix @ self.R
        Khat = self.R.T @ self.system.stiffness_matrix @ self.R
        return Mhat, Khat

    def solve(self):
        """Return (omegas, periods, modes_in_full_space)."""
        Mhat, Khat = self.reduced_matrices()
        if self.R.shape[1] == 1:
            w2 = float(np.asarray(Khat).item()) / float(np.asarray(Mhat).item())
            omegas = np.array([np.sqrt(max(w2, 0.0))])
            modes  = self.R  # only one vector
        else:
            eigvals, phi_r = eigh(Khat, Mhat)
            omegas = np.sqrt(np.maximum(eigvals, 0))
            idx = np.argsort(omegas)
            omegas = omegas[idx]
            phi_r  = phi_r[:, idx]
            modes  = self.R @ phi_r
        periods = 2 * np.pi / np.where(omegas > 0, omegas, np.inf)
        return omegas, periods, modes

    @staticmethod
    def linear_height(n_dof: int) -> np.ndarray:
        """Linearly increasing trial vector [1, 2, ..., n]."""
        return np.arange(1, n_dof + 1, dtype=float)

    @staticmethod
    def quadratic_height(n_dof: int) -> np.ndarray:
        """Quadratically increasing trial vector [1, 4, 9, ...]."""
        return np.arange(1, n_dof + 1, dtype=float) ** 2
