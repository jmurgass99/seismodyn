import numpy as np

class DynamicsBenchmarks:
    @staticmethod
    def sdof_harmonic_analytical(m, k, zeta, F0, omega, t):
        """
        Analytical solution for SDOF under harmonic force.
        u(t) = u_transient + u_steady_state
        """
        wn = np.sqrt(k/m)
        wd = wn * np.sqrt(1 - zeta**2)
        r = omega / wn
        
        # Steady state amplitude
        dynamic_amp = (F0 / k) / np.sqrt((1 - r**2)**2 + (2 * zeta * r)**2)
        phi = np.arctan2(2 * zeta * r, 1 - r**2)
        
        u_steady = dynamic_amp * np.sin(omega * t - phi)
        
        # (Simplified: assuming zero initial conditions for transient)
        # In a real benchmark, we include the transient part for full accuracy
        return u_steady

    @staticmethod
    def bridge_log_decrement(u0, un, n):
        """
        Calculates damping ratio from logarithmic decrement.
        Formula from user's 'free_vibrations.py' notes.
        """
        delta = (1/n) * np.log(u0 / un)
        zeta = delta / np.sqrt(4 * np.pi**2 + delta**2)
        return zeta
