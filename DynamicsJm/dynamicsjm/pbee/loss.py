"""
Expected loss given EDP, given IM, and expected annual loss given the hazard.

Loss is decomposed by damage state, using the cost / time / casualty values
attached to each DamageState in the FragilityCurve.
"""
from __future__ import annotations
import numpy as np
from typing import Dict, Sequence

from .fragility import FragilityCurve


class LossEstimator:
    def __init__(self, fragility: FragilityCurve):
        self.fragility = fragility

    # -------------------------------------------
    def loss_given_edp(self, edp: float | np.ndarray) -> dict:
        """
        Expected loss per realization of EDP (single scalar) or per element of
        an EDP vector.
        """
        edp_arr = np.atleast_1d(edp).astype(float)
        P_occ = self.fragility.occurrence_probs(edp_arr)   # (n, n_ds+1)
        # Costs vector: [0, c1, c2, ..., cN]
        costs = np.array([0.0] + [ds.repair_cost for ds in self.fragility.damage_states])
        times = np.array([0.0] + [ds.repair_time_days for ds in self.fragility.damage_states])
        casualties = np.array([0.0] + [ds.casualty_rate for ds in self.fragility.damage_states])
        E_cost = (P_occ @ costs)
        E_time = (P_occ @ times)
        E_cas  = (P_occ @ casualties)
        if np.isscalar(edp):
            return {
                "expected_cost": float(E_cost[0]),
                "expected_time_days": float(E_time[0]),
                "expected_casualty_rate": float(E_cas[0]),
                "occurrence_probs": P_occ[0],
            }
        return {
            "edp": edp_arr,
            "expected_cost": E_cost,
            "expected_time_days": E_time,
            "expected_casualty_rate": E_cas,
            "occurrence_probs": P_occ,
        }

    # -------------------------------------------
    def expected_annual_loss(self, edp_vs_im: callable,
                             hazard_curve,
                             im_grid: np.ndarray = None) -> dict:
        """
        Convolve fragility-cost with the site hazard curve to obtain expected
        annual loss (EAL).

        EAL = integral over IM of  E[L | IM=im] * | d lambda(IM) / d IM | * dIM

        Parameters
        ----------
        edp_vs_im : callable im -> edp (mean response)
        hazard_curve : object with .annual_rate(im) method
        im_grid : np.ndarray of IM values for the integration (default 0.05-2 g)
        """
        if im_grid is None:
            im_grid = np.linspace(0.02, 2.0, 80)
        # Approximate dlambda/dIM with central differences
        lam = np.array([hazard_curve.annual_rate(im) for im in im_grid])
        dlambda = -np.gradient(lam, im_grid)
        edp = np.array([edp_vs_im(im) for im in im_grid])
        E_per_im = self.loss_given_edp(edp)["expected_cost"]
        EAL = float(np.trapezoid(E_per_im * dlambda, im_grid))
        return {
            "EAL": EAL,
            "im_grid": im_grid,
            "edp_grid": edp,
            "expected_loss_per_im": E_per_im,
            "annual_rate_of_exceedance": lam,
        }
