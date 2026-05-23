import numpy as np
import dynamicsjm as djm

def run_solo_session():
    print("--- DynamicsJm v5.0: Modo Ingeniero Solo (Personalizado) ---")

    # 1. Load my personal criterion profile
    djm.config.load_engineer_profile("jm_default")

    # 2. Fast Model Generation
    n_stories = 6
    building = djm.BuildingGenerator.create_shear_building(n_stories, 20000, 25000000)

    # 3. Fast Analysis
    dt = 0.02
    t = np.arange(0, 10, dt)
    ag = 0.4 * np.sin(2 * np.pi * t / 0.9) * 9.81

    # F shape: (n_steps, n_dof) — each row is force at all DOFs for that timestep
    influence = np.ones(n_stories)
    F = np.outer(ag, building.mass_matrix @ influence) * (-1.0)

    solver = djm.DirectSolver()
    u, v, a = solver.solve_mdof_newmark(building, t, F)

    results = djm.DynamicResults(t, u, v, a, building)

    # 4. SOLO COMMANDS (High Impact, Low Noise)
    solo = djm.EngineerSoloEngine(building, results, djm.config.profile)

    solo.quick_check()   # One-liner status
    solo.inner_voice()   # Intuitive gut-feeling

    # 5. Personal Log (Memory for the future)
    solo.log_session("Probando cambio de rigidez en primer nivel para reducir resonancia.")

if __name__ == "__main__":
    run_solo_session()
