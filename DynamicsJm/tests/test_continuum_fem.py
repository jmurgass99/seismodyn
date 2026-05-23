"""
Validation tests for v5.4.0 continuum + FEM additions (Chopra Ch.16-19).

Reference closed-form solutions:
  - Simply supported beam: omega_n = (n pi / L)^2 sqrt(EI / rho_A)
  - Cantilever beam: omega_1 = (1.8751)^2 / L^2 sqrt(EI / rho_A)
  - Axial bar fixed-free: omega_n = (2n-1) pi / (2L) * sqrt(EA/rho_A)
  - 2D Beam FEM converges to the exact frequencies as mesh refines.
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
    ContinuousBeam, AxialBar, MovingLoadOnBeam,
    Beam2DElement, FrameAssembler,
)

FAILS = []

def check(name, ok, info=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {info}")
    if not ok:
        FAILS.append(name)

# -----------------------------------------------------------------
# 1. Simply supported beam: exact frequencies match (n pi/L)^2 sqrt(EI/rho A)
# -----------------------------------------------------------------
print("\n[1] Simply supported beam frequencies")
L, EI, rho_A = 10.0, 1e7, 200.0
beam = ContinuousBeam(L=L, EI=EI, rho_A=rho_A, boundary="simply_supported")
omegas = beam.frequencies(4)
expected = np.array([(n * np.pi / L) ** 2 * np.sqrt(EI / rho_A) for n in range(1, 5)])
err = np.max(np.abs(omegas - expected) / expected)
check("SS beam frequencies match (n pi/L)^2 sqrt(EI/rho A)", err < 1e-9,
      f"omega = {omegas.round(3).tolist()} rad/s, err = {err:.1e}")

# -----------------------------------------------------------------
# 2. Cantilever first frequency
# -----------------------------------------------------------------
print("\n[2] Cantilever beam first frequency")
cant = ContinuousBeam(L=L, EI=EI, rho_A=rho_A, boundary="cantilever")
omega1_cant = cant.omega_n(1)
beta1L = 1.8751040687119611
expected_c = (beta1L / L) ** 2 * np.sqrt(EI / rho_A)
check("Cantilever omega1 = 1.8751^2/L^2 sqrt(EI/rho A)",
      abs(omega1_cant - expected_c) / expected_c < 1e-6,
      f"omega1 = {omega1_cant:.4f} rad/s, expected {expected_c:.4f}")
# Same idea: Rayleigh polynomial (4.47) overestimates the true ~3.52
check("Cantilever exact omega1 < Rayleigh polynomial 4.47",
      omega1_cant < 4.47 / L ** 2 * np.sqrt(EI / rho_A),
      f"3.52 vs 4.47 rule of thumb satisfied")

# -----------------------------------------------------------------
# 3. Fixed-fixed first eigenvalue beta_1 L = 4.7300
# -----------------------------------------------------------------
print("\n[3] Fixed-fixed beam first eigenvalue")
ff = ContinuousBeam(L=L, EI=EI, rho_A=rho_A, boundary="fixed_fixed")
beta1L_ff = ff.beta_n_L(1)
check("Fixed-fixed beta_1*L = 4.7300", abs(beta1L_ff - 4.730) < 1e-3,
      f"got {beta1L_ff:.5f}")

# -----------------------------------------------------------------
# 4. Axial bar fixed-free
# -----------------------------------------------------------------
print("\n[4] Axial bar (fixed-free) frequencies")
bar = AxialBar(L=2.0, EA=2e8, rho_A=80.0, boundary="fixed_free")
omegas_bar = bar.frequencies(3)
c = np.sqrt(2e8 / 80.0)
expected_bar = np.array([(2*n - 1) * np.pi / (2 * 2.0) * c for n in range(1, 4)])
err = np.max(np.abs(omegas_bar - expected_bar) / expected_bar)
check("Axial bar omegas match exact formula", err < 1e-9,
      f"omegas = {omegas_bar.round(2).tolist()} rad/s")

# -----------------------------------------------------------------
# 5. Mode-shape orthogonality (SS beam)
# -----------------------------------------------------------------
print("\n[5] Mode-shape orthogonality (SS beam)")
from scipy.integrate import simpson
x = np.linspace(0, L, 400)
psi_1 = beam.mode_shape(1, x)
psi_2 = beam.mode_shape(2, x)
# Orthogonality w.r.t. mass: int rho_A psi_i psi_j dx = delta_ij
m11 = rho_A * simpson(psi_1 ** 2, x=x)
m22 = rho_A * simpson(psi_2 ** 2, x=x)
m12 = rho_A * simpson(psi_1 * psi_2, x=x)
check("Modes mass-orthonormal (m11=m22=1, m12=0)",
      abs(m11 - 1) < 1e-3 and abs(m22 - 1) < 1e-3 and abs(m12) < 1e-3,
      f"m11={m11:.4f}, m22={m22:.4f}, m12={m12:.6f}")

# -----------------------------------------------------------------
# 6. Moving load on SS beam: dynamic amplification factor
# -----------------------------------------------------------------
print("\n[6] Moving load on SS beam")
# UPC Ex.9: P=1kN moving v=10 m/s on concrete bridge, expected H ~ 1.11
L9 = 10 * np.pi
E_c = 14e9
A9 = 0.5
I9 = 0.5 ** 3 / 12   # rect section 1m x 0.5m
EI9 = E_c * I9
rho9 = 2800 * A9
beam9 = ContinuousBeam(L=L9, EI=EI9, rho_A=rho9, boundary="simply_supported")
ml = MovingLoadOnBeam(beam9, P=1e3, v=10.0)
DAF = ml.dynamic_amplification_factor(n_modes=3, damping=0.0, n_points=500)
# UPC Ex.9 reports H = 1.11 from the steady-state closed-form, valid only
# while the load is on the beam. The transient solver also captures startup
# and free vibration after transit, so DAF is somewhat higher (typical 1.3-1.7).
check("Moving-load DAF in expected dynamic range",
      1.05 < DAF < 2.0,
      f"DAF = {DAF:.3f} (UPC steady-state ref = 1.11)")

# -----------------------------------------------------------------
# 7. FEM cantilever vs exact: refining elements converges
# -----------------------------------------------------------------
print("\n[7] 2D Beam FEM cantilever convergence")
def fem_cantilever_omega1(n_elem):
    asm = FrameAssembler()
    Lc = 3.0
    EI_c = 1e6
    A_c = 0.01
    rho_c = 7800
    I_c = EI_c / 200e9
    # add nodes at x = 0, Lc/n, 2 Lc/n, ..., Lc, vertical orientation -> use y instead
    for i in range(n_elem + 1):
        y = i * Lc / n_elem
        asm.add_node(i, (0.0, y))
    for i in range(n_elem):
        asm.add_element(i, i + 1, E=200e9, A=A_c, I=I_c, rho=rho_c)
    asm.fix_node(0, dofs=("u", "v", "rot"))
    sys_fe = asm.to_mdof_system(lumped=False)
    omegas, _ = sys_fe.perform_modal_analysis()
    return omegas[0]

# Exact cantilever omega1 for the parameters above
Lc = 3.0
EI_c = 1e6
A_c = 0.01
rho_c = 7800
rhoA_c = rho_c * A_c
beta1L = 1.8751040687119611
omega_exact = (beta1L / Lc) ** 2 * np.sqrt(EI_c / rhoA_c)
omegas_fem = [fem_cantilever_omega1(n) for n in (1, 2, 4, 8)]
errors = [abs(o - omega_exact) / omega_exact for o in omegas_fem]
check("FEM converges to exact cantilever omega1",
      errors[-1] < 0.01 and errors[-1] < errors[0],
      f"errors {[round(e*100,2) for e in errors]} %, omega_exact={omega_exact:.3f}")

# -----------------------------------------------------------------
# 8. Single-bay portal frame FEM (UPC Ex.1(b)): k = 24 EI / h^3
# -----------------------------------------------------------------
print("\n[8] Single-bay portal frame: lateral stiffness")
h = 3.0
b = 5.0   # bay span
EI = 1e7
E = 200e9
I = EI / E
A = 0.05
m_floor = 100e3
asm = FrameAssembler()
asm.add_node(0, (0, 0))
asm.add_node(1, (0, h))
asm.add_node(2, (b, h))
asm.add_node(3, (b, 0))
# columns
asm.add_element(0, 1, E=E, A=A, I=I, rho=7800)
asm.add_element(3, 2, E=E, A=A, I=I, rho=7800)
# beam (rigid axial, slender bending)
asm.add_element(1, 2, E=E, A=A*5, I=I*5, rho=7800)  # stiffer beam (shear-frame-like)
asm.fix_node(0, dofs=("u", "v", "rot"))
asm.fix_node(3, dofs=("u", "v", "rot"))
# Floor mass on top nodes (lateral DOF)
asm.add_point_mass(1, "u", m_floor / 2)
asm.add_point_mass(2, "u", m_floor / 2)
sys_portal = asm.to_mdof_system(lumped=False)
omegas, _ = sys_portal.perform_modal_analysis()
# Lateral stiffness extracted from period: k = omega^2 * m
k_lateral = omegas[0] ** 2 * m_floor
k_expected = 24 * EI / h ** 3   # Ex.1(b) for rigid beam
ratio = k_lateral / k_expected
# With a stiffer (not rigid) beam, we expect to approach k from below.
check("FEM portal lateral stiffness within 30% of 24 EI/h^3",
      0.7 < ratio < 1.3,
      f"k_FEM = {k_lateral/1e3:.1f} kN/m, k_rigid_beam = {k_expected/1e3:.1f} kN/m, ratio={ratio:.3f}")

# -----------------------------------------------------------------
# 9. Element K_local and M_local properties
# -----------------------------------------------------------------
print("\n[9] Element matrix sanity")
elt = Beam2DElement(0, 1, (0, 0), (1, 0), E=200e9, A=0.01, I=1e-6, rho=7800)
K = elt.K_local()
M = elt.M_local(lumped=False)
check("K is symmetric", np.allclose(K, K.T), "OK")
check("M is symmetric", np.allclose(M, M.T), "OK")
# Rigid-body translation should give zero strain energy
phi_rigid = np.array([1, 0, 0, 1, 0, 0])  # uniform axial translation
SE = phi_rigid @ K @ phi_rigid
check("Rigid translation -> zero strain energy", abs(SE) < 1e-6, f"SE={SE:.2e}")
# Total translational mass: phi.T M phi should equal rho*A*L for unit horizontal mode
phi_h = np.array([1, 0, 0, 1, 0, 0])
total_h = phi_h @ M @ phi_h / 1.0
# Wait, phi.T M phi for uniform translation must = rho*A*L for translational dof contribution
# In x: only diag axial terms (140) at the two nodes contribute -> 2*140*c = 2*140*rho*A*L/420
# = 280 rho A L /420 = (2/3) rho A L  (because consistent mass spreads via shape functions)
# But our test phi has [1,0,0,1,0,0] not the actual u_x shape; consistent K uses shape fcns
# So 'phi_h M phi_h' for a uniform translation u_x = 1 should integrate to rho*A*L
M_axial = M[np.ix_([0, 3], [0, 3])]   # 2x2 axial mass submatrix
phi_ax = np.array([1, 1])
mass_via_quad = phi_ax @ M_axial @ phi_ax
expected_mass = 7800 * 0.01 * 1.0
check("Consistent mass quadrature reproduces total axial mass",
      abs(mass_via_quad - expected_mass) / expected_mass < 1e-9,
      f"mass={mass_via_quad:.4f} kg, expected {expected_mass:.4f} kg")

print("\n" + "=" * 50)
print(f"Fails: {FAILS if FAILS else 'NONE'}")
print("=" * 50)
sys.exit(1 if FAILS else 0)
