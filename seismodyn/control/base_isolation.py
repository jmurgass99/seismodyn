import numpy as np

class BaseIsolator:
    """
    Base class for structural control elements.
    """
    def __init__(self, k_initial: float, damping_ratio: float):
        self.k_initial = k_initial
        self.damping_ratio = damping_ratio

    def get_force(self, displacement: float, velocity: float) -> float:
        raise NotImplementedError

class LinearIsolator(BaseIsolator):
    """
    Linear elastic base isolator.
    """
    def get_force(self, displacement: float, velocity: float) -> float:
        return self.k_initial * displacement

class LeadRubberBearing(BaseIsolator):
    """
    Rigorous Lead-Rubber Bearing (LRB) using Bouc-Wen differential formulation
    for the hysteretic component, replacing the simplified bilinear model.
    """
    def __init__(self, k1: float, k2: float, q_y: float, damping_ratio: float, alpha_bw: float = 1.0, beta_bw: float = 0.5, gamma_bw: float = 0.5, n_bw: int = 1):
        super().__init__(k1, damping_ratio)
        self.k1 = k1
        self.k2 = k2
        self.q_y = q_y
        self.d_y = q_y / (k1 - k2) if k1 > k2 else q_y / k1
        
        # Bouc-Wen parameters
        self.A = alpha_bw
        self.beta = beta_bw
        self.gamma = gamma_bw
        self.n = n_bw
        
        self.z = 0.0 # Hysteretic dimensionless state variable
        self.last_disp = 0.0
        
    def get_force(self, displacement: float, velocity: float, dt: float = 0.01) -> float:
        """
        Force displacement relationship integrating Bouc-Wen.
        Requires dt to update the hysteretic state z.
        """
        # Integrate z
        if self.d_y > 0:
            dz_dt = (self.A - (abs(self.z)**self.n) * (self.gamma * np.sign(velocity * self.z) + self.beta)) * velocity / self.d_y
            self.z += dz_dt * dt
            
        force_elastic = self.k2 * displacement
        force_hysteretic = (self.k1 - self.k2) * self.d_y * self.z
        
        self.last_disp = displacement
        return force_elastic + force_hysteretic

def design_lrb(D: float, D_pb: float, t_r: float, G: float = 0.4e6, sig_y_pb: float = 10e6, xi: float = 0.05) -> LeadRubberBearing:
    """
    Complete LRB design based on geometry and material properties.
    D: External bearing diameter [m]
    D_pb: Lead core diameter [m]
    t_r: Total rubber thickness [m]
    G: Rubber shear modulus [N/m^2]
    sig_y_pb: Lead yield stress [N/m^2]
    xi: Additional viscous damping
    """
    import math
    A_bearing = math.pi * D**2 / 4
    A_pb = math.pi * D_pb**2 / 4
    A_rubber = A_bearing - A_pb
    
    # Post-yield stiffness (K2, based on rubber only)
    k2 = G * A_rubber / t_r
    
    # Characteristic strength (Q, yield of the lead core)
    q_y = A_pb * sig_y_pb
    
    # Initial stiffness K1 (typically 10x to 13x K2 for LRB)
    k1 = 10.0 * k2
    
    return LeadRubberBearing(k1=k1, k2=k2, q_y=q_y, damping_ratio=xi)

class TunedMassDamper:
    """
    Passive control system: Tuned Mass Damper (TMD).
    """
    def __init__(self, mass: float, frequency: float, damping_ratio: float):
        self.m = mass
        self.k = mass * (2 * np.pi * frequency)**2
        self.c = 2 * damping_ratio * np.sqrt(self.m * self.k)
