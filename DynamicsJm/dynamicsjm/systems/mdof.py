import numpy as np
from scipy.linalg import eigh
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional

class MDOFSystem(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    mass_matrix: np.ndarray = Field(..., description="Mass matrix (n x n)")
    stiffness_matrix: np.ndarray = Field(..., description="Stiffness matrix (n x n)")
    damping_matrix: Optional[np.ndarray] = Field(None, description="Damping matrix (n x n)")

    def perform_modal_analysis(self):
        """
        Calculates natural frequencies and mode shapes.
        Returns:
            omegas: Natural circular frequencies (sorted)
            phi: Normalized mode shapes (columns)
        """
        from .. import log_review
        log_review("Iniciando Análisis Modal (Eigenvalue Problem K*phi = w^2*M*phi)")
        
        # Solve generalized eigenvalue problem: K * phi = omega^2 * M * phi
        eigenvalues, phi = eigh(self.stiffness_matrix, self.mass_matrix)
        
        # Eigenvalues are omega^2
        omegas = np.sqrt(np.maximum(eigenvalues, 0))
        
        log_review(f"Frecuencias calculadas: {omegas}")
        
        # Sort results
        idx = np.argsort(omegas)
        omegas = omegas[idx]
        phi = phi[:, idx]
        
        # Normalize phi such that phi.T * M * phi = I (Unit Modal Mass)
        for i in range(phi.shape[1]):
            m_modal = phi[:, i].T @ self.mass_matrix @ phi[:, i]
            phi[:, i] = phi[:, i] / np.sqrt(m_modal)
            
        return omegas, phi

    def compute_rayleigh_damping(self, zeta1: float, zeta2: float, omega1: float, omega2: float):
        """
        Calculates Rayleigh Damping matrix C = a0*M + a1*K
        """
        factors = 2 * (omega1 * omega2) / (omega2**2 - omega1**2) * np.array([
            [omega2, -omega1],
            [-1/omega2, 1/omega1]
        ]) @ np.array([zeta1, zeta2])
        
        a0, a1 = factors
        self.damping_matrix = a0 * self.mass_matrix + a1 * self.stiffness_matrix
        return self.damping_matrix

    def compute_modal_properties(self):
        """
        Calculates all modal properties including participation factors and effective mass.
        """
        omegas, phi = self.perform_modal_analysis()
        
        # Influence vector (assume unit displacement in all DOFs)
        L = np.ones(self.mass_matrix.shape[0])
        
        # Participation factors: Gamma = (phi.T * M * L) / (phi.T * M * phi)
        # Since phi is normalized to M, Gamma = phi.T * M * L
        gammas = phi.T @ self.mass_matrix @ L
        
        # Effective modal mass: Meff = Gamma^2
        meff = gammas**2
        
        # Total mass
        total_mass = np.sum(np.diag(self.mass_matrix))
        
        return {
            "omegas": omegas,
            "periods": 2 * np.pi / omegas,
            "phi": phi,
            "gammas": gammas,
            "meff": meff,
            "meff_percentage": (meff / total_mass) * 100,
            "total_mass": total_mass
        }

    def perform_nonlinear_pushover(self, load_pattern: np.ndarray, story_yield_shears: np.ndarray, target_drift: float = 0.05, max_steps: int = 1000):
        """
        Nonlinear MDOF Pushover Analysis (Shear Building Approximation).
        Increments load until target roof drift or global collapse mechanism.
        Returns capacity curve (Base Shear vs Roof Displacement).
        """
        n = self.mass_matrix.shape[0]
        if len(load_pattern) != n or len(story_yield_shears) != n:
            raise ValueError("Load pattern and yield shears must match DOF size.")
            
        # Normalize load pattern
        P = load_pattern / np.sum(load_pattern)
        
        u = np.zeros(n)
        dF_scale = 100.0  # initial load step
        
        # Trackers
        V_base = [0.0]
        u_roof = [0.0]
        
        # Elasto-plastic states
        yielded = np.zeros(n, dtype=bool)
        current_stiffness = self.stiffness_matrix.copy()
        
        height = n * 3.0 # Assume 3m per story for target drift calculation
        target_u_roof = target_drift * height
        
        current_F = np.zeros(n)
        
        for step in range(max_steps):
            if u[-1] >= target_u_roof:
                break
                
            # Solve du
            try:
                du = np.linalg.solve(current_stiffness, P * dF_scale)
            except np.linalg.LinAlgError:
                # Mechanism reached
                break
                
            # Check story shears
            u_next = u + du
            # Inter-story drifts
            drifts = np.zeros(n)
            drifts[0] = u_next[0]
            for i in range(1, n):
                drifts[i] = u_next[i] - u_next[i-1]
                
            # Compute elastic story shears based on initial stiffness diagonals (shear building)
            # K_story = current_stiffness diagonal components roughly
            # For exact shear building: V_i = sum(F_j from i to n)
            current_F_next = current_F + P * dF_scale
            V_story = np.zeros(n)
            for i in range(n):
                V_story[i] = np.sum(current_F_next[i:])
                
            # Check yield
            scaling_factor = 1.0
            for i in range(n):
                if not yielded[i] and abs(V_story[i]) > story_yield_shears[i]:
                    # Find exact load factor to yield this story
                    V_current = np.sum(current_F[i:])
                    dV = V_story[i] - V_current
                    if dV != 0:
                        f = (story_yield_shears[i] - V_current) / dV
                        if 0 < f < scaling_factor:
                            scaling_factor = f
            
            # Apply scaled step
            u += du * scaling_factor
            current_F += P * dF_scale * scaling_factor
            
            # Update stiffness if yielded
            # Recalculate shears to trigger state change
            V_story = np.zeros(n)
            for i in range(n):
                V_story[i] = np.sum(current_F[i:])
                if abs(V_story[i]) >= story_yield_shears[i] * 0.999 and not yielded[i]:
                    yielded[i] = True
                    # Remove stiffness for this story (perfectly plastic)
                    # For a shear building, K is a tridiagonal matrix
                    if i == 0:
                        current_stiffness[0, 0] -= self.stiffness_matrix[0, 0] * 0.999 # Keep 0.1% to avoid singularity
                    else:
                        k_i = -self.stiffness_matrix[i, i-1]
                        current_stiffness[i-1, i-1] -= k_i * 0.999
                        current_stiffness[i, i] -= k_i * 0.999
                        current_stiffness[i-1, i] += k_i * 0.999
                        current_stiffness[i, i-1] += k_i * 0.999
            
            V_base.append(np.sum(current_F))
            u_roof.append(u[-1])
            
        return {
            "V_base": np.array(V_base),
            "u_roof": np.array(u_roof),
            "yield_states": yielded
        }
