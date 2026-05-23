import numpy as np
from pydantic import BaseModel, Field

class NonlinearSDOF(BaseModel):
    mass: float
    stiffness: float
    damping_ratio: float
    yield_force: float
    post_yield_ratio: float = 0.0 # 0.0 for perfectly plastic, >0 for hardening

    def solve_newmark_nonlinear(self, t: np.ndarray, F: np.ndarray, u0: float = 0, v0: float = 0, gamma: float = 0.5, beta: float = 0.25):
        """
        Non-linear Newmark-Beta solver (Iterative) for elasto-plastic SDOF.
        """
        dt = t[1] - t[0]
        m, k = self.mass, self.stiffness
        c = 2 * self.damping_ratio * np.sqrt(k * m)
        fy = self.yield_force
        alpha = self.post_yield_ratio
        
        n = len(t)
        u = np.zeros(n)
        v = np.zeros(n)
        a = np.zeros(n)
        fs = np.zeros(n) # Structural force (hysteretic)
        
        u[0] = u0
        v[0] = v0
        # Initial state (assuming elastic start)
        fs[0] = k * u0 
        a[0] = (F[0] - c*v0 - fs[0]) / m
        
        # Newmark constants
        a1 = 1 / (beta * dt**2)
        a2 = 1 / (beta * dt)
        a3 = 1 / (2 * beta) - 1
        a4 = gamma / (beta * dt)
        a5 = gamma / beta - 1
        a6 = dt * (gamma / (2 * beta) - 1)
        
        # State variables
        u_yield_cum = 0 # Plastic displacement offset
        
        for i in range(n - 1):
            # Predictor
            u_trial = u[i] # Initial guess
            
            # Simple Iteration (Newton-Raphson simplified)
            for _ in range(10): 
                # Internal force check (Bilinear Model)
                f_elastic = k * (u_trial - u_yield_cum)
                
                if abs(f_elastic) > fy:
                    # Yielding
                    f_s = np.sign(f_elastic) * fy + alpha * k * (u_trial - u_yield_cum - np.sign(f_elastic) * fy/k)
                    k_t = alpha * k # Tangent stiffness
                else:
                    f_s = f_elastic
                    k_t = k # Elastic stiffness
                
                # Effective residual
                r = F[i+1] - m*(a1*(u_trial - u[i]) - a2*v[i] - a3*a[i]) \
                           - c*(a4*(u_trial - u[i]) - a5*v[i] - a6*a[i]) \
                           - f_s
                
                k_eff = k_t + a1 * m + a4 * c
                du = r / k_eff
                u_trial += du
                
                if abs(du) < 1e-7:
                    break
            
            # Finalize step
            u[i+1] = u_trial
            # Update plasticity for next step (simplified kinematic hardening logic)
            f_elastic_final = k * (u[i+1] - u_yield_cum)
            if abs(f_elastic_final) > fy:
                # Update plastic offset
                u_yield_cum += (f_elastic_final - np.sign(f_elastic_final) * fy) / k
            
            fs[i+1] = f_s
            v[i+1] = a4 * (u[i+1] - u[i]) - a5 * v[i] - a6 * a[i]
            a[i+1] = a1 * (u[i+1] - u[i]) - a2 * v[i] - a3 * a[i]
            
        return u, v, fs
