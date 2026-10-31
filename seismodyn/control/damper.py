"""
Passive damping/isolation devices that can be appended to MDOF systems.

  - ViscousDamper          (linear: F = c * v_rel)
  - FrictionPendulumIsolator (bilinear hysteretic: F = mu*W + k2*u_post)

The classes know how to write into an MDOFSystem damping or stiffness matrix
between two specified DOFs (or between a DOF and ground).
"""
from __future__ import annotations
import numpy as np
from typing import Optional

from ..systems.mdof import MDOFSystem


class ViscousDamper:
    """
    Linear viscous damper between two DOFs of an MDOFSystem (or DOF<->ground).

    Append by:
        d = ViscousDamper(c=5e4, dof_i=0, dof_j=1)   # between floor 0 and 1
        d.add_to(system)
    """
    def __init__(self, c: float, dof_i: int, dof_j: Optional[int] = None):
        if c <= 0:
            raise ValueError("Damping coefficient c must be > 0")
        self.c = float(c)
        self.dof_i = int(dof_i)
        self.dof_j = None if dof_j is None else int(dof_j)

    def add_to(self, system: MDOFSystem):
        n = system.mass_matrix.shape[0]
        C = (system.damping_matrix if system.damping_matrix is not None
             else np.zeros((n, n)))
        i = self.dof_i
        if self.dof_j is None:    # to ground
            C[i, i] += self.c
        else:
            j = self.dof_j
            C[i, i] += self.c
            C[j, j] += self.c
            C[i, j] -= self.c
            C[j, i] -= self.c
        system.damping_matrix = C
        return system

    @classmethod
    def optimal_for_mode(cls, system: MDOFSystem, mode_n: int = 1,
                        target_damping: float = 0.10,
                        dof_i: int = 0, dof_j: Optional[int] = None) -> "ViscousDamper":
        """
        Choose c so the n-th modal damping ratio of `system` becomes approximately
        `target_damping` (above its current value).

        Strain-energy approach: the added modal damping from a single damper
        is  zeta_added = c * (phi_i - phi_j)^2 / (2 * omega_n * m_n)
        where m_n is the modal mass (= 1 for our mass-normalised phi).
        """
        modal = system.compute_modal_properties()
        phi_n = modal["phi"][:, mode_n - 1]
        omega = modal["omegas"][mode_n - 1]
        if dof_j is None:
            delta = phi_n[dof_i]
        else:
            delta = phi_n[dof_i] - phi_n[dof_j]
        c = target_damping * 2 * omega / max(delta ** 2, 1e-12)
        return cls(c=c, dof_i=dof_i, dof_j=dof_j)


class FrictionPendulumIsolator:
    """
    Friction-pendulum bearing (FPS) acting as a base-isolation layer.
    Bilinear hysteretic curve:

        F = sign(u)*mu*W + (W/R)*u          if |u| >= u_y (sliding)
        F = k1*u                            if |u| <  u_y (pre-slide)

    where:
        mu : friction coefficient
        W  : supported weight
        R  : pendulum radius
        u_y: yield displacement (typically 1-3 mm)
    """
    def __init__(self, mu: float, weight: float, radius: float,
                 yield_disp: float = 2e-3):
        self.mu = float(mu)
        self.W  = float(weight)
        self.R  = float(radius)
        self.u_y = float(yield_disp)
        self.k1 = self.mu * self.W / self.u_y          # initial stiffness
        self.k2 = self.W / self.R                       # post-slide stiffness

    def restoring_force(self, u: float, u_plastic: float = 0.0) -> float:
        """
        Bilinear hysteretic force for a single time step. Pass and update
        u_plastic (cumulative slip) between calls.
        """
        u_elastic = u - u_plastic
        f_lin = self.k1 * u_elastic
        f_y = self.mu * self.W
        if abs(f_lin) > f_y:
            s = np.sign(f_lin)
            return s * f_y + self.k2 * (u - s * f_y / self.k1)
        return f_lin

    def effective_period(self) -> float:
        """Long-period isolation period T_iso = 2 pi sqrt(R/g)."""
        return 2 * np.pi * np.sqrt(self.R / 9.80665)

    def summary(self) -> dict:
        return {
            "mu": self.mu, "W_kN": self.W/1e3, "R_m": self.R,
            "u_y_mm": self.u_y*1e3,
            "k1_N_m": self.k1, "k2_N_m": self.k2,
            "T_iso_s": self.effective_period(),
        }
