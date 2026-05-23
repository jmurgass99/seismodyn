import numpy as np
import matplotlib.pyplot as plt
from dynamicsjm import MDOFSystem, DirectSolver, SignalProcessor

def building_seismic_analysis():
    print("--- DynamicsJm v1.0: 3-Story Building Seismic Analysis ---")
    
    # 1. Define MDOF System (3-Story Building)
    # m_i = 10000 kg, k_i = 1e6 N/m
    m = 10000
    k = 1e6
    
    M = np.diag([m, m, m])
    K = np.array([
        [2*k, -k, 0],
        [-k, 2*k, -k],
        [0, -k, k]
    ])
    
    building = MDOFSystem(mass_matrix=M, stiffness_matrix=K)
    
    # 2. Modal Analysis
    omegas, phi = building.perform_modal_analysis()
    print(f"Natural Frequencies (Hz): {omegas / (2*np.pi)}")
    
    # 3. Rayleigh Damping (5% in first two modes)
    building.compute_rayleigh_damping(0.05, 0.05, omegas[0], omegas[1])
    
    # 4. Seismic Excitation
    # Let's create a mock earthquake record (10s)
    dt = 0.02
    t = np.arange(0, 10, dt)
    n_steps = len(t)
    ag = 0.2 * np.sin(2 * np.pi * t) * np.exp(-0.2 * t) # Simplified record
    
    # Force for seismic analysis: F = -M * 1 * ag(t)
    # 1 is the influence vector (all floors move with ground)
    influence_vec = np.ones(3)
    F = -M @ np.outer(ag, influence_vec).T # Result is (n_dof x n_steps)
    F = F.T # Now (n_steps x n_dof)
    
    # 5. Solve using Newmark-Beta
    u, v, a_rel = DirectSolver.solve_mdof_newmark(building, t, F)
    
    # 6. Signal Processing on Roof Displacement
    roof_disp = u[:, 2]
    freqs, amp = SignalProcessor.get_fft(roof_disp, dt)
    
    # 7. Results Plotting
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(t, ag, label='Ground Accel (g)', color='gray', alpha=0.5)
    ax1.plot(t, roof_disp * 100, label='Roof Disp (cm)')
    ax1.set_title("Seismic Response History")
    ax1.set_xlabel("Time (s)")
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(freqs, amp)
    ax2.set_xlim(0, 5) # Focus on first modes
    ax2.set_title("Frequency Content (FFT) of Roof Response")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.grid(True)
    
    plt.tight_layout()
    print("\nAnalysis Complete. The building has been analyzed under seismic action.")
    # plt.show()

if __name__ == "__main__":
    building_seismic_analysis()
