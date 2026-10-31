import numpy as np
from ..systems.generators import BuildingGenerator
from ..solvers.direct import DirectSolver
from ..analysis.results import DynamicResults
from .._brand import NAME as _BRAND_NAME

class StructuralOptimizer:
    @staticmethod
    def optimize_stiffness_for_drift(n_stories: int, mass: float, drift_limit: float, record_accel: np.ndarray, dt: float):
        """
        Iteratively finds the minimum constant stiffness per floor needed to satisfy a drift limit.
        (Simplified optimization)
        """
        print(f"{_BRAND_NAME}: Iniciando optimización estructural para deriva límite de {drift_limit*100}%.")
        
        # Influence vector
        influence_vec = np.ones(n_stories)
        t = np.arange(len(record_accel)) * dt
        
        # Initial guess (very low stiffness)
        k_trial = 1e6 
        
        for iteration in range(20):
            building = BuildingGenerator.create_shear_building(n_stories, mass, k_trial)
            
            F = -building.mass_matrix @ np.outer(record_accel, influence_vec).T
            u, v, a = DirectSolver.solve_mdof_newmark(building, t, F.T)
            
            res = DynamicResults(t, u, v, a, building)
            max_drift = res.get_max_summary()["max_drift"]
            
            error = max_drift / drift_limit
            print(f"  Iteración {iteration+1}: k = {k_trial/1e3:.2f} kN/m -> Max Drift = {max_drift*100:.3f}%")
            
            if abs(error - 1.0) < 0.01:
                print(f"SUCCESS: Rigidez óptima encontrada: {k_trial/1e3:.2f} kN/m")
                return k_trial
            
            # Update k (Heuristic: Stiffness is roughly inversely proportional to square of drift)
            # Actually, drift is roughly proportional to 1/k
            k_trial = k_trial * (max_drift / drift_limit)
            
        return k_trial
