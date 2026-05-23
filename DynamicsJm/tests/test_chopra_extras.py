"""
Smoke tests for v5.3.0 Chopra-aligned additions:
 - Pulse responses + shock spectrum (Ch.4)
 - Static condensation (Ch.14)
 - Caughey damping (Ch.11)
 - Wilson-theta & HHT-alpha integrators (Ch.5/20)
 - Inelastic R-mu-T spectrum (Ch.7)
"""
import os
import sys
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dynamicsjm import (
    SDOFSystem, BuildingGenerator, DirectSolver,
    Pulse, ShockSpectrum, StaticCondensation, CaugheyDamping,
    InelasticSpectrum, AccelerogramLoader,
)

FAILS = []

def check(name, ok, info=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {info}")
    if not ok:
        FAILS.append(name)

# 1. Half-sine shock spectrum: ideal peak is 1.7 for t_d/T near 0.7 (Chopra Fig 4.10)
print("\n[1] Half-sine pulse shock spectrum")
T_struct = 1.0
ratios = np.linspace(0.1, 2.0, 25)
peaks = ShockSpectrum.compute(Pulse.half_sine, F0=1.0,
                              t_d_values=ratios * T_struct,
                              T_struct=T_struct, damping=0.0)
peak_max = peaks.max()
check("Shock spectrum peak amplification > 1.5", peak_max > 1.5,
      f"max u*k/F0 = {peak_max:.3f}")
# Rectangular pulse: max amplification = 2 for t_d > T/2
peaks_rect = ShockSpectrum.compute(Pulse.rectangular, F0=1.0,
                                   t_d_values=np.array([2.0]),
                                   T_struct=1.0, damping=0.0)
check("Rectangular long pulse -> amplification ~ 2",
      abs(peaks_rect[0] - 2.0) < 0.1, f"{peaks_rect[0]:.3f}")

# 2. Static condensation on a 2-DOF system (master=0, slave=1)
print("\n[2] Static condensation")
M = np.diag([2.0, 1.0])
K = np.array([[3000.0, -1000.0], [-1000.0, 1000.0]])
M_red, K_red, T = StaticCondensation.reduce(M, K, master_dofs=[0])
# Closed form: K_red = K_mm - K_ms * K_ss^-1 * K_sm = 3000 - 1000*1000/1000 = 2000
check("Reduced stiffness 2000", abs(K_red[0, 0] - 2000) < 1e-6,
      f"K_red = {K_red[0, 0]:.3f}")
# Transformation should give u_s = 1 when u_m = 1
check("Transformation T_sm = 1", abs(T[1, 0] - 1.0) < 1e-6,
      f"T[slave]={T[1,0]:.3f}")

# 3. Caughey damping reproduces requested ratios
print("\n[3] Caughey damping (2 modes assigned)")
building = BuildingGenerator.create_shear_building(n_stories=3,
                                                   mass_per_floor=1e5,
                                                   stiffness_per_floor=5e7,
                                                   damping_ratio=0.05)
modal = building.compute_modal_properties()
omegas = modal["omegas"]
phi = modal["phi"]
C = CaugheyDamping.build(building.mass_matrix, building.stiffness_matrix,
                         modes=[0, 1], omegas=omegas, zetas=[0.03, 0.05])
# Check modal damping for mode 0: 2 zeta omega = phi^T C phi (since mass-normalised)
for n, expected in [(0, 0.03), (1, 0.05)]:
    z_actual = phi[:, n] @ C @ phi[:, n] / (2 * omegas[n])
    check(f"Caughey mode {n} damping = {expected}",
          abs(z_actual - expected) < 1e-3, f"got {z_actual:.4f}")

# 4. Wilson-theta and HHT-alpha vs Newmark on free vibration
print("\n[4] Wilson-theta and HHT-alpha vs Newmark")
sdof = SDOFSystem(mass=1.0, stiffness=400.0, damping_ratio=0.02)
t = np.linspace(0, 5, 5000)
F = np.zeros_like(t)
u_nm, _, _ = DirectSolver.newmark_beta(sdof, t, F, u0=0.01, v0=0.0)
u_w, _, _  = DirectSolver.wilson_theta_sdof(sdof, t, F, u0=0.01, v0=0.0)
err = np.max(np.abs(u_nm - u_w)) / np.max(np.abs(u_nm))
check("Wilson-theta agrees with Newmark", err < 0.05, f"rel err {err*100:.2f}%")

# HHT-alpha on a 2-DOF case
M_2 = np.diag([1.0, 1.0]); K_2 = np.array([[2.0, -1.0], [-1.0, 1.0]])
from dynamicsjm import MDOFSystem
s2 = MDOFSystem(mass_matrix=M_2, stiffness_matrix=K_2,
                damping_matrix=0.02 * (M_2 + K_2))
n = 2000
t2 = np.linspace(0, 20, n)
F2 = np.zeros((n, 2)); F2[:, 0] = 0.5 * np.sin(t2)
u_nm2, _, _ = DirectSolver.solve_mdof_newmark(s2, t2, F2)
u_hht, _, _ = DirectSolver.hht_alpha_mdof(s2, t2, F2, alpha=-0.1)
err2 = np.max(np.abs(u_nm2 - u_hht)) / np.max(np.abs(u_nm2))
check("HHT-alpha agrees with Newmark on 2DOF", err2 < 0.10,
      f"rel err {err2*100:.2f}%")

# 5. Inelastic spectrum: at long periods, equal-displacement R = mu
print("\n[5] Inelastic constant-ductility spectrum")
DOC_DIR = os.path.join(ROOT, "..", "Documentos de referencia 10. STRUCTURAL DYNAMICS")
acc, dt, _ = AccelerogramLoader.load_upc(
    os.path.join(DOC_DIR, "4. LABORATORY", "AcMx1985.txt"))
periods = np.array([0.5, 1.0, 2.0, 3.0])
result = InelasticSpectrum.constant_ductility(acc, dt, periods, target_mu=4.0,
                                              damping=0.05, tol=0.20, max_iter=30)
check("All R values finite and >= 1", np.all(result["R"] >= 1 - 1e-6),
      f"R = {result['R'].round(2)}")
# Long-period equal-displacement: R approaches mu = 4
check("R(T=3 s) approaches mu", abs(result["R"][-1] - 4.0) / 4 < 0.35,
      f"R(3s) = {result['R'][-1]:.2f}")

print("\n" + "=" * 50)
print(f"Fails: {FAILS if FAILS else 'NONE'}")
print("=" * 50)
sys.exit(1 if FAILS else 0)
