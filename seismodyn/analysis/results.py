import numpy as np
from typing import Dict, List

class DynamicResults:
    def __init__(self, t: np.ndarray, displacements: np.ndarray, velocities: np.ndarray, accelerations: np.ndarray, system):
        """
        displacements: Matrix (n_steps x n_dof)
        system: MDOFSystem or similar
        """
        self.t = t
        self.u = displacements
        self.v = velocities
        self.a = accelerations
        self.system = system

    def story_drifts(self, heights: np.ndarray = None) -> np.ndarray:
        """
        Calculates inter-story drift.
        Drift_i = (u_i - u_{i-1}) / height_i

        ``heights`` en las MISMAS unidades que los desplazamientos. Todo el paquete
        trabaja en SI (kg, N/m, m, m/s²), así que por defecto se toman 3,0 m por
        piso. Hasta 2026-11-01 el defecto era 3000 («3 m en mm») y, como los
        desplazamientos están en metros, las derivas salían mil veces menores en
        todos los llamadores que no pasaban alturas: MultiRecordIDA, run_parallel,
        services.run_ida, CostOptimizer y StructuralOptimizer no detectaban nunca
        el colapso ni activaban la restricción de deriva.
        """
        n_steps, n_dof = self.u.shape
        if heights is None:
            heights = np.full(n_dof, 3.0)  # m, coherente con el SI del paquete
            
        drifts = np.zeros_like(self.u)
        
        # First floor
        drifts[:, 0] = self.u[:, 0] / heights[0]
        
        # Other floors
        for i in range(1, n_dof):
            drifts[:, i] = (self.u[:, i] - self.u[:, i-1]) / heights[i]
            
        return drifts

    def story_shears(self) -> np.ndarray:
        """
        Calculates story shears at each floor using K * u.
        """
        # Story shear V_i = sum(k_j * Delta_u_j) for j from i to n
        # Faster way: Internal forces F_s = K * u
        # For shear building, the story shear above level i is related to the stiffness of the levels above.
        
        # We'll use a more general approach: V = sum(m_j * a_total_j)
        # Or simpler for shear buildings: V_i = K[i, :] @ u
        n_steps, n_dof = self.u.shape
        shears = np.zeros((n_steps, n_dof))
        
        for i in range(n_steps):
            # Internal forces vector
            f_internal = self.system.stiffness_matrix @ self.u[i, :]
            # In a shear building, the shear at story 'i' is the sum of forces from floors 'i' to top
            for j in range(n_dof):
                shears[i, j] = np.sum(f_internal[j:])
                
        return shears

    def base_shear(self) -> np.ndarray:
        """
        Returns total base shear over time.
        """
        shears = self.story_shears()
        return shears[:, 0]
        
    def get_max_summary(self, heights: np.ndarray = None) -> Dict:
        drifts = self.story_drifts(heights)
        shears = self.story_shears()
        
        return {
            "max_displacement": np.max(np.abs(self.u)),
            "max_drift": np.max(np.abs(drifts)),
            "max_base_shear": np.max(np.abs(shears[:, 0])),
            "critical_story_drift": np.argmax(np.max(np.abs(drifts), axis=0)) + 1,
            "max_drifts_per_floor": np.max(np.abs(drifts), axis=0)
        }
