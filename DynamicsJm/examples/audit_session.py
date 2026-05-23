import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import dynamicsjm as djm

def perform_peer_review():
    print("--- DynamicsJm v2.5: Peer Review & Audit Session ---")
    
    # 1. Activate Auditor Mode
    djm.config.set_mode("technical_review")
    
    # 2. Reconstruct the model being audited
    # Case: Building with a suspect time step and high damping
    building = djm.BuildingGenerator.create_shear_building(
        n_stories=3,
        mass_per_floor=10000,
        stiffness_per_floor=1000000
    )
    
    # 3. Simulation with a potentially "bad" time step (dt=0.1s is too big for high modes)
    dt = 0.1
    t = np.arange(0, 5, dt)
    ag = 0.3 * np.sin(2 * np.pi * t / 0.5) # Ground motion
    
    # Force
    influence_vec = np.ones(3)
    F = -building.mass_matrix @ np.outer(ag, influence_vec).T
    F = F.T
    
    u, v, a_rel = djm.DirectSolver.solve_mdof_newmark(building, t, F)
    
    # 4. Technical Audit
    results = djm.DynamicResults(t, u, v, a_rel, building)
    
    # Parameters for NSR-10 Comparison (Bogota example)
    params = {"aa": 0.15, "av": 0.20, "fa": 1.2, "fv": 1.6}
    
    auditor = djm.TechnicalReview(building, results, code_params=params)
    
    # Run audit checks
    auditor.check_bad_practices()
    auditor.compare_against_code("NSR-10")
    
    # 5. Generate Evidence
    print(auditor.generate_audit_text())
    
    # Fingerprint check
    print(f"Huella Digital de Reproducibilidad: {auditor.get_reproducibility_fingerprint()}")

if __name__ == "__main__":
    perform_peer_review()
