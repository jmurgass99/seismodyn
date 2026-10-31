import numpy as np
from .mdof import MDOFSystem

class BuildingGenerator:
    @staticmethod
    def create_shear_building(n_stories: int, mass_per_floor: float, stiffness_per_floor: float, damping_ratio: float = 0.05):
        """
        Generates MDOF matrices for a shear building (classic model).
        Assumes floor masses and inter-story stiffnesses are constant if passed as single values.
        """
        # Convert to arrays if they are single values
        if isinstance(mass_per_floor, (int, float)):
            m = np.full(n_stories, mass_per_floor)
        else:
            m = np.array(mass_per_floor)
            
        if isinstance(stiffness_per_floor, (int, float)):
            k = np.full(n_stories, stiffness_per_floor)
        else:
            k = np.array(stiffness_per_floor)
            
        # Mass Matrix (Diagonal)
        M = np.diag(m)
        
        # Stiffness Matrix (Tridiagonal)
        K = np.zeros((n_stories, n_stories))
        for i in range(n_stories):
            # Stiffness to floor below
            K[i, i] += k[i]
            if i > 0:
                K[i, i-1] = -k[i]
                K[i-1, i] = -k[i]
            
            # Stiffness to floor above (if not top floor)
            if i < n_stories - 1:
                K[i, i] += k[i+1]
                
        system = MDOFSystem(mass_matrix=M, stiffness_matrix=K)
        
        # Add Rayleigh Damping by default using first two modes
        omegas, _ = system.perform_modal_analysis()
        if n_stories > 1:
            system.compute_rayleigh_damping(damping_ratio, damping_ratio, omegas[0], omegas[1])
        else:
            # SDOF damping
            system.damping_matrix = 2 * damping_ratio * omegas[0] * M
            
        return system
