"""
Static condensation (Guyan reduction) and Caughey damping.

Static condensation partitions DOFs into 'master' (m) and 'slave' (s):
    [K_mm K_ms] [u_m]     [F_m]
    [K_sm K_ss] [u_s]  =  [F_s]

If F_s = 0 (typical for massless rotational DOFs), then
    u_s = -K_ss^{-1} K_sm u_m
    K_red = K_mm - K_ms K_ss^{-1} K_sm
    M_red = M_mm + T^T M_sm + M_ms T + T^T M_ss T   with T = -K_ss^{-1} K_sm
"""
from __future__ import annotations
import numpy as np
from typing import Sequence


class StaticCondensation:
    @staticmethod
    def reduce(M: np.ndarray, K: np.ndarray,
               master_dofs: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply Guyan reduction. Returns (M_red, K_red, T) where T maps master to
        full displacement: u = [I; T] @ u_m for the master/slave partition.
        """
        n = K.shape[0]
        master = np.asarray(master_dofs, dtype=int)
        slave  = np.array([i for i in range(n) if i not in master], dtype=int)

        K_mm = K[np.ix_(master, master)]
        K_ms = K[np.ix_(master, slave)]
        K_sm = K[np.ix_(slave,  master)]
        K_ss = K[np.ix_(slave,  slave)]

        if slave.size == 0:
            return M.copy(), K.copy(), np.eye(n)

        T_sm = -np.linalg.solve(K_ss, K_sm)
        # Build transformation T of size n x len(master)
        T = np.zeros((n, master.size))
        for i, im in enumerate(master):
            T[im, i] = 1.0
        for i, isl in enumerate(slave):
            T[isl, :] = T_sm[i, :]

        K_red = T.T @ K @ T
        M_red = T.T @ M @ T
        return M_red, K_red, T


class CaugheyDamping:
    """
    Caughey series damping:
        C = M * sum_n a_n * (M^{-1} K)^n
    For n_terms == 2 with terms 0 and 1 this collapses to classical Rayleigh.
    Provides direct assignment of modal damping ratios to several modes.
    """

    @staticmethod
    def build(M: np.ndarray, K: np.ndarray,
              modes: Sequence[int], omegas: np.ndarray,
              zetas: Sequence[float]) -> np.ndarray:
        """
        Build a Caughey damping matrix that exactly assigns the requested
        damping ratios to the chosen modes.
        """
        modes = np.asarray(modes, dtype=int)
        omegas = np.asarray(omegas, dtype=float)
        zetas = np.asarray(zetas, dtype=float)
        n_terms = modes.size
        if zetas.size != n_terms:
            raise ValueError("modes and zetas must have the same length.")

        # Build A: A[i, j] = omega_i^(2j-1)
        A = np.zeros((n_terms, n_terms))
        for i, im in enumerate(modes):
            wi = omegas[im]
            for j in range(n_terms):
                A[i, j] = 0.5 * wi ** (2 * j - 1)
        a = np.linalg.solve(A, zetas)

        # Build C
        M_inv_K = np.linalg.solve(M, K)
        C = np.zeros_like(M)
        powmat = np.eye(M.shape[0])
        for j in range(n_terms):
            C += a[j] * (M @ powmat)
            powmat = powmat @ M_inv_K
        return C

    @staticmethod
    def modal_damping_matrix(M: np.ndarray, phi: np.ndarray,
                             zetas: Sequence[float]) -> np.ndarray:
        """
        Assemble C from per-mode damping ratios using the mass-normalised
        modal matrix:  C = M phi diag(2 zeta_n omega_n) phi^T M
        (zetas vector length = n_modes; user must provide omega via phi).
        """
        raise NotImplementedError("Use Caughey.build with explicit omegas.")
