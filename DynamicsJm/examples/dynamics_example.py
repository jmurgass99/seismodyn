import numpy as np
import matplotlib.pyplot as plt
from dynamicsjm import SDOFSystem, DirectSolver, ResponseSpectrum

def run_example():
    print("--- DynamicsJm: Structural Dynamics Example ---")
    
    # 1. Replicating the Bridge Example from free_vibrations.py
    # Bridge: m=1e6 kg, T=2s (approx), zeta=0.02
    m = 1e6
    T_approx = 2.0
    k = (2 * np.pi / T_approx)**2 * m
    zeta = 0.02
    
    bridge = SDOFSystem(mass=m, stiffness=k, damping_ratio=zeta)
    
    t = np.linspace(0, 10, 1000)
    u_free = bridge.free_vibration(t, u0=0.005, v0=0) # 5mm initial displacement
    
    print(f"Bridge Properties:")
    print(f"  Natural Frequency: {bridge.frequency_n:.2f} Hz")
    print(f"  Natural Period: {bridge.period_n:.2f} s")
    
    # 2. Forced Vibration with Newmark-Beta
    # Harmonic Force: F(t) = 100kN * sin(omega*t)
    omega_force = bridge.omega_n * 0.9 # Near resonance
    F_t = 100000 * np.sin(omega_force * t)
    
    u_forced, v_forced, a_forced = DirectSolver.newmark_beta(bridge, t, F_t)
    
    # 3. Response Spectrum (Simplified)
    periods = np.linspace(0.1, 3.0, 30)
    # Mock ground acceleration (sine pulse)
    mock_accel = 0.5 * np.sin(2 * np.pi * t) 
    psa = ResponseSpectrum.compute_pseudo_spectral_acceleration(mock_accel, t[1]-t[0], periods)
    
    # Plotting
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(t, u_free * 1000, label='Free Vibration (5mm offset)')
    ax1.plot(t, u_forced * 1000, label='Forced Vibration (100kN sin)')
    ax1.set_title("SDOF Response")
    ax1.set_ylabel("Displacement (mm)")
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(periods, psa)
    ax2.set_title("Response Spectrum")
    ax2.set_xlabel("Period (s)")
    ax2.set_ylabel("PSA (m/s2)")
    ax2.grid(True)
    
    plt.tight_layout()
    print("\nCalculations complete. Plots generated (if running in interactive mode).")
    # plt.show() # Uncomment if running locally

if __name__ == "__main__":
    run_example()
