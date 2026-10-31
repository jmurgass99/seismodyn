import numpy as np
from ..systems.sdof import SDOFSystem

class DuhamelSolver:
    @staticmethod
    def solve_sdof(system: SDOFSystem, t: np.ndarray, F: np.ndarray) -> np.ndarray:
        """
        Solves SDOF using Duhamel's Integral via convolution.
        u(t) = (1/m*wd) * sum( F(tau) * exp(-zeta*wn*(t-tau)) * sin(wd*(t-tau)) * dtau )
        """
        dt = t[1] - t[0]
        m = system.mass
        wd = system.omega_d
        wn = system.omega_n
        zeta = system.damping_ratio
        
        # Unit impulse response function h(t)
        h = (1 / (m * wd)) * np.exp(-zeta * wn * t) * np.sin(wd * t)
        
        # u(t) is the convolution of F and h
        u = np.convolve(F, h, mode='full') * dt
        
        # Return only the first len(t) points
        return u[:len(t)]
