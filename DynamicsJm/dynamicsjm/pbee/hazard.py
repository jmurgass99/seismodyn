"""
Site-specific seismic hazard curve, lambda(IM) = annual rate of exceedance.

A common parametric form (power-law tail) is:

    lambda(IM) = k0 * (IM)^(-k)

Fitted from a few (IM, lambda) data points by linear regression in log-log.
"""
from __future__ import annotations
import numpy as np


class HazardCurve:
    def __init__(self, k0: float, k: float):
        self.k0 = float(k0)
        self.k = float(k)

    def annual_rate(self, im: float) -> float:
        if im <= 0:
            return float("inf")
        return self.k0 * im ** (-self.k)

    def return_period(self, im: float) -> float:
        rate = self.annual_rate(im)
        return float("inf") if rate <= 0 else 1.0 / rate

    @classmethod
    def fit(cls, im: np.ndarray, lam: np.ndarray) -> "HazardCurve":
        """Fit k0, k from (im, lambda) data via least squares in log-log space."""
        x = np.log(np.asarray(im, dtype=float))
        y = np.log(np.asarray(lam, dtype=float))
        # y = log(k0) - k*x
        A = np.column_stack([np.ones_like(x), -x])
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        return cls(k0=float(np.exp(sol[0])), k=float(sol[1]))

    def im_at_return_period(self, T_R_years: float) -> float:
        """Inverse: find IM such that the return period equals T_R."""
        if T_R_years <= 0:
            return 0.0
        return (self.k0 * T_R_years) ** (1.0 / self.k)

    def summary(self) -> dict:
        return {"k0": self.k0, "k": self.k,
                "IM_475yr": self.im_at_return_period(475),
                "IM_2475yr": self.im_at_return_period(2475)}
