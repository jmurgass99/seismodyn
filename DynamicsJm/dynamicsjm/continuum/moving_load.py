"""
Point loads moving across a beam (Chopra Sec.17.x, UPC Ex.9, Ex.12, Ex.14).

For a simply supported beam with a single load P moving at constant speed v:

    F(x, t) = P * delta(x - v*t)   for 0 <= v*t <= L
    F(x, t) = 0                    otherwise

The modal generalised force becomes:
    F_n(t) = P * psi_n(v t)
"""
from __future__ import annotations
import numpy as np
from typing import Tuple

from .beam import ContinuousBeam
from ..solvers.direct import DirectSolver
from ..systems.sdof import SDOFSystem


class MovingLoadOnBeam:
    """
    Single point load P moving at constant speed v on an Euler-Bernoulli beam.
    Multiple loads can be modelled by superposition (linear system).
    """

    def __init__(self, beam: ContinuousBeam, P: float, v: float):
        self.beam = beam
        self.P = float(P)
        self.v = float(v)

    def transit_time(self) -> float:
        return self.beam.L / self.v

    def solve(self, t: np.ndarray, x_eval: np.ndarray,
              n_modes: int = 4, damping: float = 0.02) -> np.ndarray:
        """
        Compute u(x, t) using modal superposition.
        Returns u of shape (len(t), len(x_eval)).
        """
        u = np.zeros((len(t), len(x_eval)))
        for n in range(1, n_modes + 1):
            wn = self.beam.omega_n(n)
            sdof = SDOFSystem(mass=1.0, stiffness=wn ** 2,
                              damping_ratio=damping)
            # Position of the load at each time
            x_load = self.v * t
            in_span = (x_load >= 0) & (x_load <= self.beam.L)
            # Generalised force: F_n(t) = P psi_n(v t)
            phi_at_load = np.zeros_like(t)
            xl = x_load[in_span]
            phi_at_load[in_span] = self.beam.mode_shape(n, xl)
            F_n = self.P * phi_at_load
            q, _, _ = DirectSolver.newmark_beta(sdof, t, F_n)
            u += np.outer(q, self.beam.mode_shape(n, x_eval))
        return u

    def dynamic_amplification_factor(self, n_modes: int = 4,
                                     damping: float = 0.02,
                                     n_points: int = 400) -> float:
        """Ratio max(u_dyn at midspan) / u_static at midspan."""
        L = self.beam.L
        t_end = self.transit_time() * 1.5   # 50% tail
        t = np.linspace(0, t_end, n_points)
        u = self.solve(t, np.array([L / 2.0]),
                       n_modes=n_modes, damping=damping)
        u_dyn = np.max(np.abs(u[:, 0]))
        # Static central deflection of a midspan point load P on a SS beam
        u_stat = self.P * L ** 3 / (48 * self.beam.EI)
        return u_dyn / u_stat
