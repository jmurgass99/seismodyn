import numpy as np
from dynamicsjm.risk.loss_model import FEMAP58LossModel, EarthquakeRiskAnalyzer
from dynamicsjm.control.base_isolation import LeadRubberBearing
from dynamicsjm.systems.sdof import SDOFSystem
from dynamicsjm.solvers.direct import DirectSolver

def run_integrated_risk_analysis():
    print("--- DYNAMICSJM: INTEGRATED RISK & CONTROL ANALYSIS ---")

    # 1. Define the System (Building Model)
    mass = 50000  # kg
    k_structure = 2e6  # N/m
    zeta = 0.05
    system = SDOFSystem(mass=mass, stiffness=k_structure, damping_ratio=zeta)

    # 2. Add Control System (Bilinear Isolator from Textbook logic)
    isolator = LeadRubberBearing(k1=1e6, k2=0.1e6, q_y=50000, damping_ratio=0.1)
    print(f"Added Control System: {type(isolator).__name__}")

    # 3. Seismic Excitation (Sample Ground Motion)
    t = np.linspace(0, 10, 1000)
    ag = 0.5 * np.sin(2 * np.pi * 1.5 * t) * np.exp(-0.2 * t)

    # 4. Solve Dynamics (using Newmark-Beta via DirectSolver)
    solver = DirectSolver()
    F = -system.mass * ag
    u, v, a = solver.newmark_beta(system, t, F)
    peak_idr = np.max(np.abs(u)) / 3.0  # Assume 3m story height
    print(f"Peak Inter-story Drift Ratio (IDR): {peak_idr:.4f}")

    # 5. Risk Assessment (FEMA P-58)
    sm1_model = FEMAP58LossModel.structural_member_1()
    analyzer = EarthquakeRiskAnalyzer([sm1_model])

    edp_data = {"SM1_50": peak_idr}
    total_loss, breakdown = analyzer.estimate_scenario_loss(edp_data)

    print("\n--- SEISMIC LOSS ESTIMATION (FEMA P-58) ---")
    print(f"Expected Repair Cost: ${total_loss:,.2f}")
    print(f"Loss Breakdown: {breakdown}")

    if total_loss < 50000:
        print("\nPerformance Objective Met: Low repair costs expected.")
    else:
        print("\nHigh Risk Detected: Consider upgrading the isolation system.")

if __name__ == "__main__":
    run_integrated_risk_analysis()
