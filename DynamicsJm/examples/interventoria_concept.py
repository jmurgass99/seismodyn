import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import dynamicsjm as djm

def generate_formal_concept():
    print("--- DynamicsJm v3.5: Generación de Concepto de Interventoría ---")
    
    # 1. Recrear modelo del contratista (con un error: deriva alta)
    building = djm.BuildingGenerator.create_shear_building(
        n_stories=5,
        mass_per_floor=20000,
        stiffness_per_floor=15000000 # Muy flexible a propósito
    )
    
    # 2. Simulación
    dt = 0.02
    t = np.arange(0, 10, dt)
    ag = 0.35 * np.sin(2 * np.pi * t / 1.1) * 9.81 # Sismo fuerte en periodo resonante
    
    F = -building.mass_matrix @ np.outer(ag, np.ones(5)).T
    u, v, a = djm.DirectSolver.solve_mdof_newmark(building, t, F.T)
    
    results = djm.DynamicResults(t, u, v, a, building)
    
    # 3. Interventoría
    params = {"code_name": "NSR-10", "uso": "II (Estructuras de Ocupación Especial)"}
    interv = djm.InterventoriaReviewEngine(building, results, code_params=params)
    
    # Ejecutar revisiones
    interv.verify_normative()
    interv.check_numerical_validity()
    interv.identify_structural_risks()
    
    # 4. Generar Concepto Final
    print(interv.generate_interventoria_concept())

if __name__ == "__main__":
    generate_formal_concept()
