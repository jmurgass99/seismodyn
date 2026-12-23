"""
Controlled MDOF time-history response with TMDs and viscous dampers attached.
"""
from __future__ import annotations
import numpy as np
from typing import Optional

from ..systems.mdof import MDOFSystem
from ..solvers.direct import DirectSolver
from .tmd import TunedMassDamper
from .damper import ViscousDamper


class ControlledMDOFResponse:
    """
    Helper to combine an MDOFSystem (the structure) with attached devices and
    compute its time-history response under base or external excitation.
    """

    def __init__(self, structure: MDOFSystem):
        self.structure = structure
        self.tmd_at: dict = {}                   # node_index -> TunedMassDamper
        self.dampers: list[ViscousDamper] = []

    # ------------- attachment helpers -------------
    def attach_tmd(self, node_index: int, tmd: TunedMassDamper):
        """Couple a TMD to floor `node_index`."""
        self.tmd_at[int(node_index)] = tmd
        return self

    def attach_damper(self, damper: ViscousDamper):
        self.dampers.append(damper)
        return self

    # ------------- assembled system -------------
    def assemble(self) -> MDOFSystem:
        """
        Build the global system that includes structure + TMD masses.
        TMD DOFs are appended at the end (one per TMD).
        """
        M = self.structure.mass_matrix.copy()
        K = self.structure.stiffness_matrix.copy()
        C = (self.structure.damping_matrix.copy()
             if self.structure.damping_matrix is not None
             else np.zeros_like(M))
        r = self.structure.seismic_influence()
        # Add viscous dampers in place
        for d in self.dampers:
            i = d.dof_i
            j = d.dof_j
            if j is None:
                C[i, i] += d.c
            else:
                C[i, i] += d.c; C[j, j] += d.c
                C[i, j] -= d.c; C[j, i] -= d.c
        # Expand for each TMD
        for node, tmd in self.tmd_at.items():
            n = M.shape[0]
            M_new = np.zeros((n + 1, n + 1)); M_new[:n, :n] = M
            K_new = np.zeros((n + 1, n + 1)); K_new[:n, :n] = K
            C_new = np.zeros((n + 1, n + 1)); C_new[:n, :n] = C
            new = n
            M_new[new, new]   = tmd.m_t
            K_new[node, node] += tmd.k_t
            K_new[new,  new ] += tmd.k_t
            K_new[node, new ] -= tmd.k_t
            K_new[new,  node] -= tmd.k_t
            C_new[node, node] += tmd.c_t
            C_new[new,  new ] += tmd.c_t
            C_new[node, new ] -= tmd.c_t
            C_new[new,  node] -= tmd.c_t
            M, K, C = M_new, K_new, C_new
            r = np.append(r, r[node])
        return MDOFSystem(mass_matrix=M, stiffness_matrix=K, damping_matrix=C,
                          influence_vector=r)

    # ------------- transient analysis -------------
    def seismic_response(self, ground_accel: np.ndarray, dt: float):
        """
        Return (t, u, v, a) under base acceleration. TMD DOFs are *not* loaded
        by the ground (their inertia is excited only through coupling).
        """
        sys = self.assemble()
        n = sys.mass_matrix.shape[0]
        n_struct = self.structure.mass_matrix.shape[0]
        n_steps = len(ground_accel)
        t = np.arange(n_steps) * dt
        # Influence vector: structural DOFs only
        influence = np.zeros(n)
        influence[:n_struct] = self.structure.seismic_influence()
        F = (-sys.mass_matrix @ np.outer(ground_accel, influence).T).T
        u, v, a = DirectSolver.solve_mdof_newmark(sys, t, F)
        return t, u, v, a

    # ------------- effective damping summary -------------
    def equivalent_modal_damping(self, mode_n: int = 1) -> float:
        """
        Approximate the effective damping ratio of the controlled system at
        mode n (strain-energy method).
        """
        sys = self.assemble()
        modal = sys.compute_modal_properties()
        phi = modal["phi"][:, mode_n - 1]
        omega = modal["omegas"][mode_n - 1]
        if sys.damping_matrix is None:
            return 0.0
        z_n = phi.T @ sys.damping_matrix @ phi / (2 * omega)
        return float(z_n)
