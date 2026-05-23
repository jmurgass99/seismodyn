import numpy as np
import matplotlib.pyplot as plt
from dynamicsjm import NonlinearSDOF, Visualizer

def hysteresis_demo():
    print("--- DynamicsJm v1.5: Non-linear Hysteresis Demo ---")
    
    # 1. Define Non-linear SDOF (Elasto-plastic)
    # m=1, k=100 (T=0.62s), Yield Force = 2.0 N
    m, k = 1.0, 100.0
    sdof = NonlinearSDOF(
        mass=m, 
        stiffness=k, 
        damping_ratio=0.05, 
        yield_force=2.0, 
        post_yield_ratio=0.05 # 5% hardening
    )
    
    # 2. Large Harmonic Force to induce yielding
    dt = 0.01
    t = np.arange(0, 10, dt)
    F = 5.0 * np.sin(2 * np.pi * t / 0.6) # Near resonance + High force
    
    # 3. Solve Non-linear Newmark
    u, v, fs = sdof.solve_newmark_nonlinear(t, F)
    
    # 4. Plot Hysteresis
    print("Generating Hysteresis Plot...")
    Visualizer.plot_hysteresis(u, fs, title="Non-linear Response: Bilinear Kinematic Hardening")
    
    # Note: For animation, we would use Visualizer.animate_building in an interactive env.
    print("\nHysteresis demo complete. Plastic deformation and energy dissipation visible.")

if __name__ == "__main__":
    hysteresis_demo()
