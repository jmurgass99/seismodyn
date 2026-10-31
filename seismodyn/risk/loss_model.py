import numpy as np
from typing import List, Union

class FEMAP58LossModel:
    """
    Implementation of FEMA P-58 Loss Models based on EaRL (Earthquake Risk & Loss).
    This class handles the probabilistic estimation of repair costs based on 
    Engineering Demand Parameters (EDPs) like Inter-story Drift Ratio (IDR).
    """

    def __init__(self, name: str, capacity: float, theta1: float, n1: float, w1: float, theta2: float, n2: float):
        self.name = name
        self.capacity = capacity
        self.theta1 = theta1
        self.n1 = n1
        self.w1 = w1
        self.theta2 = theta2
        self.n2 = n2

    def calculate_loss(self, edp: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Calculates the expected loss for a given EDP value.
        Formula derived from EaRL's MATLAB implementation:
        Loss = Capacity * [w1 * (EDP^n1 / (theta1^n1 + EDP^n1)) + (1-w1) * (EDP^n2 / (theta2^n2 + EDP^n2))]
        """
        term1 = (self.w1 * (edp**self.n1)) / (self.theta1**self.n1 + edp**self.n1)
        term2 = ((1 - self.w1) * (edp**self.n2)) / (self.theta2**self.n2 + edp**self.n2)
        return self.capacity * (term1 + term2)

    @classmethod
    def structural_member_1(cls):
        """Predefined model for SM1 (50th percentile) from EaRL"""
        return cls(
            name="SM1_50",
            capacity=226291,
            theta1=0.035,
            n1=6.40,
            w1=0.709,
            theta2=0.065,
            n2=3.44
        )

class EarthquakeRiskAnalyzer:
    """
    High-level analyzer for seismic risk integration.
    """
    def __init__(self, loss_models: List[FEMAP58LossModel]):
        self.loss_models = loss_models

    def estimate_scenario_loss(self, edp_results: dict):
        """
        Estimates total scenario loss based on dynamic analysis results.
        edp_results: dict mapping component names to peak EDP values.
        """
        total_loss = 0
        breakdown = {}
        
        for model in self.loss_models:
            if model.name in edp_results:
                loss = model.calculate_loss(edp_results[model.name])
                total_loss += loss
                breakdown[model.name] = loss
                
        return total_loss, breakdown
