"""
Lognormal fragility curves and damage states (PEER PBEE framework, FEMA P-58).

A fragility curve gives the probability that a damage state is reached or
exceeded conditional on the engineering demand parameter (EDP):

    P(DS >= ds_i | EDP = x) = Phi( ln(x / theta_i) / beta_i )

where theta_i is the median EDP and beta_i is the lognormal dispersion.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Sequence
from scipy.stats import norm


@dataclass
class DamageState:
    name: str
    median_edp: float        # theta_i — median EDP capacity
    dispersion: float        # beta_i  — log-std of capacity
    repair_cost: float = 0.0 # USD (or local currency)
    repair_time_days: float = 0.0
    casualty_rate: float = 0.0    # fraction of building population

    def exceedance_prob(self, edp: float) -> float:
        if edp <= 0: return 0.0
        return float(norm.cdf(np.log(edp / self.median_edp) / self.dispersion))


@dataclass
class FragilityCurve:
    """
    A complete fragility for a component or building: ordered list of damage
    states (DS1 < DS2 < ...) with their lognormal parameters.
    """
    name: str
    edp_name: str            # 'drift', 'pfa', 'accel', etc.
    damage_states: List[DamageState] = field(default_factory=list)

    def add_damage_state(self, ds: DamageState) -> "FragilityCurve":
        self.damage_states.append(ds)
        self.damage_states.sort(key=lambda d: d.median_edp)
        return self

    # -----------------------------------------------------------
    def exceedance_probs(self, edp: np.ndarray) -> np.ndarray:
        """
        Matrix (n_edp, n_ds) of P(DS >= ds_i | EDP).
        """
        edp = np.asarray(edp, dtype=float)
        P = np.zeros((edp.size, len(self.damage_states)))
        for i, ds in enumerate(self.damage_states):
            mask = edp > 0
            P[mask, i] = norm.cdf(np.log(edp[mask] / ds.median_edp) / ds.dispersion)
        return P

    def occurrence_probs(self, edp: np.ndarray) -> np.ndarray:
        """
        P(DS = ds_i | EDP). Built from differences of cumulative DS probabilities.
        """
        P_exc = self.exceedance_probs(edp)
        # Add a "no damage" column at the start
        n_edp = P_exc.shape[0]
        P_occ = np.zeros((n_edp, len(self.damage_states) + 1))
        P_occ[:, 0] = 1.0 - P_exc[:, 0]
        for i in range(len(self.damage_states) - 1):
            P_occ[:, i + 1] = P_exc[:, i] - P_exc[:, i + 1]
        P_occ[:, -1] = P_exc[:, -1]
        return P_occ

    def severity_at(self, edp: float) -> str:
        """Return the highest DS reached at probability >= 50%."""
        for ds in reversed(self.damage_states):
            if ds.exceedance_prob(edp) >= 0.5:
                return ds.name
        return "no_damage"

    # -----------------------------------------------------------
    @staticmethod
    def hazus_drift_default(name: str = "Generic-RC-frame") -> "FragilityCurve":
        """
        HAZUS-style fragility for an RC moment frame using inter-storey drift
        as EDP. Medians and dispersions are illustrative defaults; replace with
        project-specific data for real assessments.
        """
        fc = FragilityCurve(name=name, edp_name="drift")
        fc.add_damage_state(DamageState("slight",   0.0033, 0.50,
                                        repair_cost=20_000,  repair_time_days=10))
        fc.add_damage_state(DamageState("moderate", 0.0067, 0.50,
                                        repair_cost=80_000,  repair_time_days=30))
        fc.add_damage_state(DamageState("extensive",0.0200, 0.50,
                                        repair_cost=250_000, repair_time_days=90))
        fc.add_damage_state(DamageState("complete", 0.0533, 0.50,
                                        repair_cost=600_000, repair_time_days=180,
                                        casualty_rate=0.02))
        return fc
