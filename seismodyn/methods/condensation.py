"""
Static condensation (Guyan reduction) and Caughey damping.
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
    """

    @staticmethod
    def build(M: np.ndarray, K: np.ndarray,
              modes: Sequence[int], omegas: np.ndarray,
              zetas: Sequence[float]) -> np.ndarray:
        modes = np.asarray(modes, dtype=int)
        omegas = np.asarray(omegas, dtype=float)
        zetas = np.asarray(zetas, dtype=float)
        n_terms = modes.size
        if zetas.size != n_terms:
            raise ValueError("modes and zetas must have the same length.")

        A = np.zeros((n_terms, n_terms))
        for i, im in enumerate(modes):
            wi = omegas[im]
            for j in range(n_terms):
                A[i, j] = 0.5 * wi ** (2 * j - 1)
        a = np.linalg.solve(A, zetas)

        M_inv_K = np.linalg.solve(M, K)
        C = np.zeros_like(M, dtype=float)
        powmat = np.eye(M.shape[0])
        for j in range(n_terms):
            C += a[j] * (M @ powmat)
            powmat = powmat @ M_inv_K
        return C

    @staticmethod
    def modal_damping_matrix(
        M: np.ndarray,
        phi: np.ndarray,
        zetas: Sequence[float],
        K: np.ndarray | None = None,
        omegas: Sequence[float] | None = None,
    ) -> np.ndarray:
        """
        Assemble C from per-mode damping ratios using Wilson & Penzien (1972)
        modal superposition:
            C = sum_n (M phi_n) (2 zeta_n omega_n / M_n*) (M phi_n)^T
        where M_n* = phi_n^T M phi_n.
        """
        M = np.asarray(M, dtype=float)
        phi = np.asarray(phi, dtype=float)
        zetas_arr = np.asarray(zetas, dtype=float)
        n_modes = zetas_arr.size
        if phi.shape[1] < n_modes:
            raise ValueError("phi must have at least len(zetas) columns.")

        if omegas is not None:
            w_arr = np.asarray(omegas, dtype=float)[:n_modes]
        elif K is not None:
            K_arr = np.asarray(K, dtype=float)
            w_arr = np.zeros(n_modes)
            for n in range(n_modes):
                pn = phi[:, n]
                mn = float(pn.T @ M @ pn)
                kn = float(pn.T @ K_arr @ pn)
                w_arr[n] = np.sqrt(max(kn / max(mn, 1e-15), 0.0))
        else:
            w_arr = np.ones(n_modes)

        C = np.zeros_like(M, dtype=float)
        for n in range(n_modes):
            pn = phi[:, n]
            mn = float(pn.T @ M @ pn)
            if mn <= 0.0:
                continue
            mp = M @ pn
            C += (2.0 * zetas_arr[n] * w_arr[n] / (mn ** 2)) * np.outer(mp, mp)
        return 0.5 * (C + C.T)
