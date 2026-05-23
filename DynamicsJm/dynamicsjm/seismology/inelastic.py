"""
Constant-ductility (R-mu-T) inelastic response spectra (Chopra Ch.7).
Uses NonlinearSDOF (elasto-plastic / bilinear) and a bisection on the yield
force F_y until the achieved ductility matches the target mu.
"""
from __future__ import annotations
import numpy as np

from ..systems.nonlinear_sdof import NonlinearSDOF
from ..systems.sdof import SDOFSystem
from ..solvers.direct import DirectSolver


class InelasticSpectrum:
    @staticmethod
    def constant_ductility(accel_history: np.ndarray, dt: float,
                           periods: np.ndarray, target_mu: float = 2.0,
                           damping: float = 0.05,
                           post_yield: float = 0.0,
                           tol: float = 0.05,
                           max_iter: int = 25) -> dict:
        """
        For each period T, find the yield force F_y such that the achieved
        ductility u_max / u_y is approximately `target_mu`.

        Returns dict with arrays:
            R       : strength-reduction factor F_y_elastic / F_y
            Sa_y    : yield acceleration (m/s^2)
            mu      : achieved ductility
            u_y     : yield displacement (m)
            u_max   : peak displacement (m)
        """
        periods = np.asarray(periods, dtype=float)
        n = len(periods)
        R = np.zeros(n)
        Sa_y = np.zeros(n)
        mu = np.zeros(n)
        u_y = np.zeros(n)
        u_max = np.zeros(n)
        t = np.arange(len(accel_history)) * dt
        F_ext = -accel_history    # unit mass

        for i, T in enumerate(periods):
            wn = 2 * np.pi / T
            m = 1.0
            k = wn ** 2

            # Elastic peak demand for unit mass
            sdof = SDOFSystem(mass=m, stiffness=k, damping_ratio=damping)
            u_el, _, _ = DirectSolver.newmark_beta(sdof, t, F_ext)
            f_el = k * np.max(np.abs(u_el))    # elastic strength demand

            # Bisection on R = f_el / f_y
            R_lo, R_hi = 1.0, 8.0
            R_now = target_mu      # initial guess from equal-displacement rule
            mu_now = 0.0
            uy_now, umax_now = 0.0, 0.0
            for _ in range(max_iter):
                f_y = f_el / R_now
                uy_now = f_y / k
                nl = NonlinearSDOF(mass=m, stiffness=k, damping_ratio=damping,
                                   yield_force=f_y, post_yield_ratio=post_yield)
                u_nl, _, _ = nl.solve_newmark_nonlinear(t, F_ext)
                umax_now = float(np.max(np.abs(u_nl)))
                mu_now = umax_now / max(uy_now, 1e-12)
                if abs(mu_now - target_mu) / target_mu < tol:
                    break
                # If we get too much ductility -> structure too weak -> reduce R
                if mu_now > target_mu:
                    R_hi = R_now
                else:
                    R_lo = R_now
                R_now = 0.5 * (R_lo + R_hi)
            R[i] = R_now
            mu[i] = mu_now
            u_y[i] = uy_now
            u_max[i] = umax_now
            Sa_y[i] = f_y / m
        return {
            "periods": periods,
            "R": R,
            "Sa_y": Sa_y,
            "mu": mu,
            "u_y": u_y,
            "u_max": u_max,
        }
