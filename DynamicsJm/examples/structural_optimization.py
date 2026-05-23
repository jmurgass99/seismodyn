import numpy as np
import dynamicsjm as djm

def run_optimization():
    print("--- DynamicsJm v4.0: Optimización Estructural (Legendario) ---")
    
    # 1. Target: Minimize stiffness for a 3-story building to meet 1% drift
    n_stories = 3
    mass = 20000 # 20 Ton
    drift_limit = 0.01 # 1%
    
    # 2. Seismic Record (PGA scaled to 0.3g)
    dt = 0.02
    t = np.arange(0, 10, dt)
    ag = 0.3 * np.sin(2 * np.pi * t / 0.5) * 9.81
    
    # 3. Run Optimization Engine
    opt_k = djm.StructuralOptimizer.optimize_stiffness_for_drift(
        n_stories, mass, drift_limit, ag, dt
    )
    
    print(f"\nRESULTADO FINAL:")
    print(f"Rigidez mínima requerida por piso: {opt_k/1e3:.2f} kN/m")
    print(f"Este diseño cumple exactamente con la deriva del {drift_limit*100}% ahorrando material.")

if __name__ == "__main__":
    run_optimization()
