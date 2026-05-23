import numpy as np
import matplotlib.pyplot as plt
from dynamicsjm import BuildingGenerator, SeismicCode, ResponseSpectrum, DirectSolver

def normative_check():
    print("--- DynamicsJm v1.5: Normative Seismic Check (NSR-10) ---")
    
    # 1. Generate 5-Story Building automatically
    # Mass: 20 ton/floor, Stiffness: 50,000 kN/m
    building = BuildingGenerator.create_shear_building(
        n_stories=5, 
        mass_per_floor=20000, 
        stiffness_per_floor=50000000
    )
    
    omegas, phi = building.perform_modal_analysis()
    T1 = 2 * np.pi / omegas[0]
    print(f"Fundamental Period T1: {T1:.3f} s")
    
    # 2. Get Design Spectrum (NSR-10: Bogota Example Aa=0.15, Av=0.20, Fa=1.2, Fv=1.6)
    periods, sa_design = SeismicCode.nsr10_spectrum(aa=0.15, av=0.20, fa=1.2, fv=1.6)
    
    # Design Acceleration for T1
    sa_t1 = np.interp(T1, periods, sa_design)
    print(f"Design Acceleration (NSR-10) at T1: {sa_t1:.3f} g")
    
    # 3. Real Record Analysis (Scaling mock record to PGA 0.25g)
    dt = 0.02
    t = np.arange(0, 20, dt)
    raw_accel = np.sin(2 * np.pi * t / 0.5) * np.exp(-0.1 * t)
    ag = (raw_accel / np.max(np.abs(raw_accel))) * 0.25 * 9.81
    
    # Compute Response Spectrum of the Record
    psa_record = ResponseSpectrum.compute_pseudo_spectral_acceleration(ag / 9.81, dt, periods)
    
    # 4. Plot Comparison
    plt.figure(figsize=(10, 6))
    plt.plot(periods, sa_design, label='NSR-10 Design Spectrum (Bogota)', lw=2)
    plt.plot(periods, psa_record, label='Record Response Spectrum (PGA=0.25g)', alpha=0.7)
    plt.axvline(T1, color='red', linestyle='--', label=f'Building T1 = {T1:.2f}s')
    plt.scatter([T1], [sa_t1], color='red', s=100, zorder=5)
    
    plt.title("Normative Comparison: Design vs Record")
    plt.xlabel("Period (s)")
    plt.ylabel("Acceleration (g)")
    plt.legend()
    plt.grid(True)
    print("\nNormative check complete. Design acceleration highlighted on spectrum.")
    # plt.show()

if __name__ == "__main__":
    normative_check()
