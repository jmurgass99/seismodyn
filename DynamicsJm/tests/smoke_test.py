"""
Smoke test for DynamicsJm covering:
 - SDOF free vibration (UPC Exercise 4: bridge)
 - Forced harmonic vibration (UPC Exercise 5)
 - Duhamel vs Newmark agreement
 - MDOF modal (UPC Exercise 15: 2-storey building)
 - Building Generator + Newmark MDOF + DynamicResults
 - Response spectrum on the AcMx1985 record (UPC lab)
 - NSR-10 / ASCE 7 design spectra shapes
"""
import os
import sys
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")

# Force ASCII-safe stdout on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dynamicsjm import (
    SDOFSystem, MDOFSystem, BuildingGenerator,
    DirectSolver, DuhamelSolver,
    ResponseSpectrum, SeismicCode,
    DynamicResults, StructuralDiagnosisEngine,
    DynamicsBenchmarks,
)

FAILS = []

def check(name, ok, info=""):
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}: {info}")
    if not ok:
        FAILS.append(name)

# ---------------------------------------------------------------
# 1. SDOF free vibration: bridge with m=1e6 kg
# ---------------------------------------------------------------
print("\n[1] SDOF free vibration (bridge)")
m, k, zeta = 1e6, (2*np.pi/0.15)**2 * 1e6, 0.0128
sdof = SDOFSystem(mass=m, stiffness=k, damping_ratio=zeta)
t = np.linspace(0, 3, 6000)
u = sdof.free_vibration(t, u0=5e-3, v0=0)
check("Period close to 0.15 s", abs(sdof.period_n - 0.15) < 1e-3, f"T={sdof.period_n:.4f}s")
# After 20 cycles (~3 s) amplitude should be ~ u0 * exp(-2*pi*n*zeta)
expected_ratio = np.exp(-2*np.pi*20*zeta)
end_amp = np.abs(u[-1])
# Use max abs in last cycle to be robust to phase
last_cycle = np.abs(u[-int(0.15/(t[1]-t[0])):])
ratio = last_cycle.max() / 5e-3
check("Log-decrement decay matches", abs(ratio - expected_ratio) / expected_ratio < 0.15,
      f"ratio={ratio:.4f}, expected={expected_ratio:.4f}")

# DynamicsBenchmarks log decrement reverse
zeta_back = DynamicsBenchmarks.bridge_log_decrement(5e-3, 1e-3, 20)
check("Log-decrement formula reproduces 1.28%", abs(zeta_back - 0.0128) < 5e-4,
      f"zeta_back={zeta_back*100:.3f}%")

# ---------------------------------------------------------------
# 2. SDOF Newmark vs analytical harmonic steady-state
# ---------------------------------------------------------------
print("\n[2] Newmark vs analytical harmonic (UPC Ex.5 mass-spring)")
# UPC Ex.5 portal: weight 100 kN, T=0.9s -> mass = 100e3/9.81 ~ 10194 kg, k=487 kN/m
g = 9.81
m, k, zeta = 100e3/g, 487e3, 0.05
sdof = SDOFSystem(mass=m, stiffness=k, damping_ratio=zeta)
wn = sdof.omega_n
F0 = m * 2.0                       # ground accel amplitude 2 m/s^2 -> F0 = m*a0
Omega = wn                         # resonance
t = np.linspace(0, 30, 12000)
F = F0 * np.sin(Omega * t)
u_nm, _, _ = DirectSolver.newmark_beta(sdof, t, F)
u_an = DynamicsBenchmarks.sdof_harmonic_analytical(m, k, zeta, F0, Omega, t)
# Steady-state amplitude at resonance: F0 / (k * 2*zeta) = 0.41 m
amp_nm = np.max(np.abs(u_nm[-1000:]))
amp_an = F0/(k*2*zeta)
check("Resonance amplitude (Newmark)", abs(amp_nm - amp_an) / amp_an < 0.15,
      f"|u|_max numeric={amp_nm:.4f} m, analytic={amp_an:.4f} m")

# ---------------------------------------------------------------
# 3. Duhamel vs Newmark
# ---------------------------------------------------------------
print("\n[3] Duhamel integral vs Newmark")
sdof = SDOFSystem(mass=1.0, stiffness=1.0, damping_ratio=0.05)
t = np.arange(0, 20, 0.05)
F = np.sin(t)
u_d = DuhamelSolver.solve_sdof(sdof, t, F)
u_n, _, _ = DirectSolver.newmark_beta(sdof, t, F)
err = np.max(np.abs(u_d - u_n)) / np.max(np.abs(u_n))
check("Duhamel ~ Newmark for harmonic", err < 0.10,
      f"max rel error={err*100:.2f}%")

# ---------------------------------------------------------------
# 4. MDOF modal (UPC Exercise 15)
# ---------------------------------------------------------------
print("\n[4] MDOF modal — UPC Ex.15 two-storey 150t/100t")
M = np.diag([150e3, 100e3])
K = np.array([[60e6, -30e6], [-30e6, 30e6]])
sys2 = MDOFSystem(mass_matrix=M, stiffness_matrix=K)
omegas, phi = sys2.perform_modal_analysis()
check("omega1 ~ 10 rad/s", abs(omegas[0] - 10) < 0.3, f"{omegas[0]:.3f}")
check("omega2 ~ 24.5 rad/s", abs(omegas[1] - 24.5) < 0.8, f"{omegas[1]:.3f}")

# ---------------------------------------------------------------
# 5. Building generator + Newmark + DynamicResults
# ---------------------------------------------------------------
print("\n[5] BuildingGenerator + DynamicResults")
bld = BuildingGenerator.create_shear_building(n_stories=3, mass_per_floor=2e4,
                                              stiffness_per_floor=1e6,
                                              damping_ratio=0.05)
dt = 0.01
t = np.arange(0, 10, dt)
ag = 0.3 * 9.81 * np.sin(2*np.pi*1.5*t) * np.exp(-0.15*t)
n_dof = bld.mass_matrix.shape[0]
F = (-bld.mass_matrix @ np.outer(ag, np.ones(n_dof)).T).T
u, v, a = DirectSolver.solve_mdof_newmark(bld, t, F)
res = DynamicResults(t, u, v, a, bld)
summary = res.get_max_summary()
check("Drift summary populated", summary["max_drift"] > 0, str(summary["max_drifts_per_floor"]))
diag = StructuralDiagnosisEngine(bld, res).diagnose()
check("StructuralDiagnosis returns text", len(diag["diagnosis"]) >= 3,
      f"{len(diag['diagnosis'])} lines")

# ---------------------------------------------------------------
# 6. Response spectrum from AcMx1985 (UPC LAB)
# ---------------------------------------------------------------
print("\n[6] Response spectrum on AcMx1985 record")
DOC_DIR = os.path.join(ROOT, "..", "Documentos de referencia 10. STRUCTURAL DYNAMICS")
record_file = os.path.join(DOC_DIR, "4. LABORATORY", "AcMx1985.txt")
record = np.loadtxt(record_file, comments="#") * 0.01  # dm/s^2 -> m/s^2
periods = np.linspace(0.05, 4.0, 25)
psa = ResponseSpectrum.compute_pseudo_spectral_acceleration(record, dt=0.02,
                                                            periods=periods, damping=0.05)
check("PSA is positive and finite", np.all(np.isfinite(psa)) and np.all(psa > 0),
      f"max(Sa)={psa.max():.3f} m/s^2")

# ---------------------------------------------------------------
# 7. Design spectra shape sanity
# ---------------------------------------------------------------
print("\n[7] NSR-10 and ASCE 7 design spectra shape")
p1, sa1 = SeismicCode.nsr10_spectrum(aa=0.20, av=0.25, fa=1.2, fv=1.6)
p2, sa2 = SeismicCode.asce7_spectrum(sds=0.5, sd1=0.3)
check("NSR-10 monotonic decrease after plateau", sa1[200] < sa1[100],
      f"sa(100)={sa1[100]:.3f}, sa(200)={sa1[200]:.3f}")
check("ASCE 7 monotonic decrease after Ts", sa2[200] < sa2[100],
      f"sa(100)={sa2[100]:.3f}, sa(200)={sa2[200]:.3f}")

print("\n" + "=" * 50)
print(f"Fails: {FAILS if FAILS else 'NONE'}")
print("=" * 50)
sys.exit(1 if FAILS else 0)
