"""
Cost-driven structural optimisation.

Searches for column dimensions that minimise material cost (concrete + steel)
while satisfying drift, period and storey-shear constraints from a dynamic
analysis. Uses scipy.optimize.minimize with SLSQP and penalty terms.
"""
from __future__ import annotations
import numpy as np
from typing import Dict
from scipy.optimize import minimize

from ..systems.generators import BuildingGenerator
from ..solvers.direct import DirectSolver
from ..analysis.results import DynamicResults


# Reference unit costs (USD per m^3, USD per kg). User can override.
DEFAULT_PRICES = {
    "concrete_per_m3": 350.0,   # USD/m^3 of concrete
    "steel_per_kg":    1.20,    # USD/kg of reinforcement
    "rho_steel":       7850.0,  # kg/m^3
    "steel_ratio":     0.02,    # 2% reinforcement of column section
}


def column_cost(section_area: float, n_columns_per_floor: int, story_h: float,
                n_floors: int, prices: Dict = None) -> float:
    """Total cost of all concrete columns + reinforcement."""
    p = {**DEFAULT_PRICES, **(prices or {})}
    vol_per_col = section_area * story_h
    vol_total = vol_per_col * n_columns_per_floor * n_floors
    cost_concrete = vol_total * p["concrete_per_m3"]
    steel_mass = vol_total * p["steel_ratio"] * p["rho_steel"]
    cost_steel = steel_mass * p["steel_per_kg"]
    return cost_concrete + cost_steel


def stiffness_from_square_columns(b: float, E: float, h: float,
                                  n_columns: int = 4) -> float:
    """Inter-storey lateral stiffness from cantilevered columns (k = 12 EI / h^3)."""
    I = b ** 4 / 12.0
    return n_columns * 12 * E * I / h ** 3


class CostOptimizer:
    """
    Find the column side `b` that minimises cost subject to drift, period
    and storey-shear constraints under a given seismic record.
    """

    def __init__(self, n_floors: int, mass_per_floor: float,
                 story_height: float, E: float,
                 record_accel: np.ndarray, dt: float,
                 damping_ratio: float = 0.05,
                 drift_limit: float = 0.01,
                 period_limit: float = None,
                 base_shear_limit: float = None,
                 n_columns_per_floor: int = 4,
                 b_bounds: tuple = (0.15, 1.20),
                 prices: Dict = None):
        self.n_floors = n_floors
        self.mass = mass_per_floor
        self.story_h = story_height
        self.E = E
        self.record = record_accel
        self.dt = dt
        self.damping = damping_ratio
        self.drift_limit = drift_limit
        self.period_limit = period_limit
        self.shear_limit = base_shear_limit
        self.n_cols = n_columns_per_floor
        self.b_bounds = b_bounds
        self.prices = prices or DEFAULT_PRICES

    # -----------------------------------------------------------------
    def _analyse(self, b: float):
        k = stiffness_from_square_columns(b, self.E, self.story_h, self.n_cols)
        building = BuildingGenerator.create_shear_building(
            self.n_floors, self.mass, k, damping_ratio=self.damping)
        t = np.arange(len(self.record)) * self.dt
        influence = np.ones(self.n_floors)
        F = (-building.mass_matrix @ np.outer(self.record, influence).T).T
        u, v, a = DirectSolver.solve_mdof_newmark(building, t, F)
        res = DynamicResults(t, u, v, a, building)
        modal = building.compute_modal_properties()
        return {
            "drift": float(res.get_max_summary()["max_drift"]),
            "T1":    float(modal["periods"][0]),
            "Vb":    float(np.max(np.abs(res.base_shear()))),
            "k":     k,
        }

    def cost(self, b: float) -> float:
        return column_cost(b * b, self.n_cols, self.story_h,
                           self.n_floors, self.prices)

    def _objective(self, b_arr: np.ndarray) -> float:
        b = float(b_arr[0])
        analysis = self._analyse(b)
        cost = self.cost(b)
        penalty = 0.0
        if analysis["drift"] > self.drift_limit:
            penalty += 1e4 * (analysis["drift"] / self.drift_limit - 1) ** 2
        if self.period_limit is not None and analysis["T1"] > self.period_limit:
            penalty += 1e3 * (analysis["T1"] / self.period_limit - 1) ** 2
        if self.shear_limit is not None and analysis["Vb"] > self.shear_limit:
            penalty += 1e3 * (analysis["Vb"] / self.shear_limit - 1) ** 2
        return cost * (1.0 + penalty)

    def run(self, b0: float = None) -> Dict:
        if b0 is None:
            b0 = 0.5 * (self.b_bounds[0] + self.b_bounds[1])
        result = minimize(self._objective, x0=np.array([b0]),
                          method="L-BFGS-B",
                          bounds=[self.b_bounds],
                          options={"maxiter": 30, "ftol": 1e-3})
        b_opt = float(result.x[0])
        analysis = self._analyse(b_opt)
        return {
            "b_opt_m": b_opt,
            "cost_usd": self.cost(b_opt),
            "T1_s":    analysis["T1"],
            "max_drift": analysis["drift"],
            "base_shear_N": analysis["Vb"],
            "k_per_storey_N_m": analysis["k"],
            "converged": result.success,
            "iterations": int(result.nit),
        }
