"""
Modal Response Spectrum Analysis (MRSA) for shear buildings.

Given an MDOF system and a design / recorded spectrum Sa(T) [m/s^2], compute:
 - modal contributions (peak floor displacement and storey shear for each mode)
 - combined response using SRSS or CQC
 - base shear, overturning moment, equivalent static floor forces.

References: Chopra Ch.13; UPC Problems PDF Ex.18, Ex.19.
"""
from __future__ import annotations
import numpy as np
from typing import Callable, Tuple


class ModalResponseSpectrumAnalysis:
    def __init__(self, system, sa_function: Callable[[float], float],
                 damping: float = 0.05, n_modes: int = None,
                 storey_heights: np.ndarray = None):
        """
        sa_function : callable Sa(T_seconds) -> spectral acceleration in m/s^2.
                      Can be built with `np.interp` over a discrete spectrum.
        damping     : modal damping ratio (used in CQC combination).
        n_modes     : number of modes to retain. Default: all.
        storey_heights : heights (m) measured from the base to each storey.
                         Used for overturning moment.
        """
        system.require_one_lateral_dof_per_story("El MRSA (cortantes y momento de vuelco)")
        self.system = system
        self.sa = sa_function
        self.damping = damping
        modal = system.compute_modal_properties()
        self.omegas = modal["omegas"]
        self.periods = modal["periods"]
        self.phi = modal["phi"]
        self.gammas = modal["gammas"]
        self.meff = modal["meff"]
        self.meff_pct = modal["meff_percentage"]
        if n_modes is None:
            n_modes = len(self.omegas)
        self.n_modes = int(n_modes)
        n_dof = system.mass_matrix.shape[0]
        if storey_heights is None:
            storey_heights = np.arange(1, n_dof + 1) * 3.0
        self.heights = np.asarray(storey_heights, dtype=float)

    def modal_responses(self):
        """
        Return per-mode peak displacement vectors u_n and storey shear vectors V_n.

        u_n  = Gamma_n * phi_n * (Sa_n / omega_n^2)
        F_n  = M * Gamma_n * phi_n * Sa_n   (equivalent lateral forces)
        V_i  = sum of F_n from floor i to top
        """
        M = self.system.mass_matrix
        n_dof = M.shape[0]
        u_list, F_list, V_list, Sa_list = [], [], [], []
        for n in range(self.n_modes):
            T_n = self.periods[n]
            omega_n = self.omegas[n]
            Sa_n = float(self.sa(T_n))
            Sa_list.append(Sa_n)
            phi_n = self.phi[:, n]
            Gamma_n = self.gammas[n]
            u_n = Gamma_n * phi_n * (Sa_n / omega_n ** 2)
            F_n = M @ (Gamma_n * phi_n) * Sa_n
            V_n = np.array([np.sum(F_n[i:]) for i in range(n_dof)])
            u_list.append(u_n)
            F_list.append(F_n)
            V_list.append(V_n)
        return {
            "Sa": np.array(Sa_list),
            "u":  np.array(u_list),
            "F":  np.array(F_list),
            "V":  np.array(V_list),
        }

    def combine_srss(self, vectors: np.ndarray) -> np.ndarray:
        return np.sqrt(np.sum(vectors ** 2, axis=0))

    def combine_cqc(self, vectors: np.ndarray) -> np.ndarray:
        """Complete Quadratic Combination (Der Kiureghian)."""
        z = self.damping
        N = vectors.shape[0]
        rho = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                bij = self.omegas[i] / self.omegas[j]
                num = 8 * z ** 2 * (1 + bij) * bij ** 1.5
                den = (1 - bij ** 2) ** 2 + 4 * z ** 2 * bij * (1 + bij) ** 2
                rho[i, j] = num / den if den > 0 else 0.0
        comb = np.zeros(vectors.shape[1])
        for k in range(vectors.shape[1]):
            comb[k] = np.sqrt(np.maximum(
                vectors[:, k] @ rho @ vectors[:, k], 0.0))
        return comb

    def run(self, combination: str = "SRSS") -> dict:
        modal = self.modal_responses()
        comb_fn = self.combine_srss if combination.upper() == "SRSS" else self.combine_cqc
        u_comb = comb_fn(modal["u"])
        F_comb = comb_fn(modal["F"])
        V_comb = comb_fn(modal["V"])
        base_shear = V_comb[0]
        overturning = float(np.sum(modal["F"][0] * self.heights))  # 1st mode est.
        overturning_comb = float(np.sum(F_comb * self.heights))
        return {
            "periods": self.periods[: self.n_modes],
            "Sa": modal["Sa"],
            "modal_u": modal["u"],
            "modal_F": modal["F"],
            "modal_V": modal["V"],
            "u_comb": u_comb,
            "F_comb": F_comb,
            "V_comb": V_comb,
            "base_shear": float(base_shear),
            "overturning_moment": float(overturning_comb),
            "mass_participation_pct": self.meff_pct[: self.n_modes],
            "cumulative_meff_pct": float(np.sum(self.meff_pct[: self.n_modes])),
        }
