import numpy as np
from dynamicsjm import (
    BuildingGenerator, DirectSolver, DynamicResults, StructuralDiagnosisEngine
)

def generate_senior_report():
    print("--- DynamicsJm v2.0: Professional Senior Report Demo ---")
    
    # 1. Generate an 8-story building (intentionally a bit flexible)
    # Mass: 25 ton, Stiffness: 35000 kN/m
    building = BuildingGenerator.create_shear_building(
        n_stories=8,
        mass_per_floor=25000,
        stiffness_per_floor=35000000,
        damping_ratio=0.05
    )
    
    # 2. Strong seismic record
    dt = 0.02
    t = np.arange(0, 15, dt)
    # Mock earthquake (strong motion)
    ag = 0.4 * np.sin(2 * np.pi * t / 0.8) * np.exp(-0.15 * t) * 9.81
    
    # 3. Simulation
    influence_vec = np.ones(8)
    F = -building.mass_matrix @ np.outer(ag, influence_vec).T
    F = F.T
    
    u, v, a_rel = DirectSolver.solve_mdof_newmark(building, t, F)
    
    # 4. Results Processing
    results = DynamicResults(t, u, v, a_rel, building)
    
    # 5. Expert Diagnosis
    engine = StructuralDiagnosisEngine(building, results)
    engine.print_report()
    
    # 6. Design Data
    summary = results.get_max_summary()
    print("DATOS PARA DISEÑO:")
    print(f"  Cortante Basal Máximo: {summary['max_base_shear']/1000:.2f} kN")
    print(f"  Deriva Máxima: {summary['max_drift']*100:.2f}% (Piso {summary['critical_story_drift']})")

if __name__ == "__main__":
    generate_senior_report()
