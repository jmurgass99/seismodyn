"""
Validation tests for v5.6.0 additions extracted from external repos:
  - Vibration control (TMD, viscous damper, FPS isolator)
  - PBEE (fragility, loss, hazard)
  - Section calculator (rectangular, circular, hollow, I-shape, T-shape)
  - ETABS live link (graceful unavailable case)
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
    SDOFSystem, MDOFSystem, BuildingGenerator,
    TunedMassDamper, ViscousDamper, FrictionPendulumIsolator,
    ControlledMDOFResponse,
    FragilityCurve, DamageState, LossEstimator, HazardCurve,
    Rectangular, Circular, HollowCircular, HollowRectangular,
    IShape, TShape, CompositeSection,
    ETABSLink,
    DirectSolver,
)

FAILS = []

def check(name, ok, info=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {info}")
    if not ok:
        FAILS.append(name)


# ============================================================
# 1) TMD - Den Hartog optima
# ============================================================
print("\n[1] TMD Den Hartog optima for mu = 2%")
m_main, k_main = 1000.0, 1e5
tmd = TunedMassDamper(m_main, k_main, main_damping_ratio=0.02, mass_ratio=0.02)
summ = tmd.summary()
# f_opt = 1/(1+0.02) = 0.9804
check("Tuning ratio f_opt", abs(summ["tuning_ratio_f_opt"] - 1/1.02) < 1e-6,
      f"{summ['tuning_ratio_f_opt']:.4f}")
# zeta_opt = sqrt(3*0.02 / (8*1.02^3)) = 0.0851
expected_z = np.sqrt(3*0.02/(8*1.02**3))
check("TMD damping ratio zeta_opt",
      abs(summ["TMD_damping_ratio_zeta_opt"] - expected_z) < 1e-6,
      f"{summ['TMD_damping_ratio_zeta_opt']:.4f}, expected {expected_z:.4f}")
# DAF reduction: bare SDOF at resonance = 1/(2*0.02) = 25; with TMD ~ 10-15
H_no = 1/(2*0.02)
H_with = float(tmd.dynamic_magnification_with_tmd(np.array([1.0]))[0])
check("TMD reduces DAF at resonance vs bare",
      H_with < H_no/1.5,
      f"H_with={H_with:.2f}, H_bare={H_no:.2f}")

# ============================================================
# 2) Viscous damper - optimal_for_mode
# ============================================================
print("\n[2] Viscous damper - target modal damping")
bld = BuildingGenerator.create_shear_building(3, 2e5, 3e7, damping_ratio=0.02)
d = ViscousDamper.optimal_for_mode(bld, mode_n=1,
                                   target_damping=0.10,
                                   dof_i=0, dof_j=None)
bld_d = ViscousDamper(d.c, dof_i=0).add_to(bld)
modal_after = bld_d.compute_modal_properties()
phi1 = modal_after["phi"][:, 0]
omega1 = modal_after["omegas"][0]
z1 = phi1.T @ bld_d.damping_matrix @ phi1 / (2 * omega1)
# Should be near 0.10 + original (0.02) = ~0.12. Tolerance ±30% (strain-energy approx)
check("Modal damping ~ 10% added", 0.07 < z1 < 0.20,
      f"zeta_1 = {z1*100:.2f}%")

# ============================================================
# 3) FPS isolator - Tiso > 2 s typical
# ============================================================
print("\n[3] Friction pendulum isolator")
iso = FrictionPendulumIsolator(mu=0.06, weight=10e6, radius=2.5)
T_iso = iso.effective_period()
check("FPS isolation period > 2 s",
      T_iso > 2.0, f"T_iso = {T_iso:.2f} s")
# Bilinear restoring force at small displacement: linear; at large: ~ mu*W + kp*u
f_small = iso.restoring_force(1e-4, 0)
f_large = iso.restoring_force(0.05, 0)
check("FPS force grows past slip threshold", abs(f_large) > abs(f_small)*10,
      f"f(0.1mm)={f_small:.1f} N, f(50mm)={f_large:.1f} N")

# ============================================================
# 4) ControlledMDOFResponse - TMD reduces top-floor response
# ============================================================
print("\n[4] Top-floor response reduction with TMD")
# Build a 5-storey building tuned to T1
bld5 = BuildingGenerator.create_shear_building(5, 2e5, 5e7, damping_ratio=0.02)
m_top = 2e5
modal_5 = bld5.compute_modal_properties()
omega1_5 = modal_5["omegas"][0]
k1_eq = omega1_5**2 * sum(np.diag(bld5.mass_matrix))   # rough
tmd5 = TunedMassDamper(main_mass=sum(np.diag(bld5.mass_matrix)),
                       main_stiffness=k1_eq,
                       main_damping_ratio=0.02, mass_ratio=0.02)
ctrl = ControlledMDOFResponse(bld5).attach_tmd(node_index=4, tmd=tmd5)
# Resonant harmonic base excitation at omega1
dt = 0.01
t = np.arange(0, 30, dt)
ag = 0.5 * np.sin(omega1_5 * t)
t_c, u_c, v_c, a_c = ctrl.seismic_response(ag, dt)
top_with_tmd = float(np.max(np.abs(u_c[-2000:, 4])))   # floor 5 (index 4)
# Without TMD
F_bare = (-bld5.mass_matrix @ np.outer(ag, np.ones(5)).T).T
u_bare, _, _ = DirectSolver.solve_mdof_newmark(bld5, t, F_bare)
top_bare = float(np.max(np.abs(u_bare[-2000:, 4])))
check("TMD reduces resonant top response",
      top_with_tmd < top_bare,
      f"|u_top| bare = {top_bare*1000:.2f} mm, with TMD = {top_with_tmd*1000:.2f} mm")

# ============================================================
# 5) Fragility - HAZUS-style defaults
# ============================================================
print("\n[5] Fragility curve")
fc = FragilityCurve.hazus_drift_default()
P = fc.exceedance_probs(np.array([0.001, 0.005, 0.02, 0.06]))
# Below first DS median (0.0033) ⇒ low DS1 prob; at 0.06 ⇒ all DSs ~1
check("Low drift -> very low exceedance prob", P[0, 0] < 0.2,
      f"P(slight | drift=0.1%) = {P[0,0]:.3f}")
check("Very high drift -> all DS ~1", np.all(P[3] > 0.5),
      f"P at drift=6%: {P[3].round(3).tolist()}")
# Severity at moderate drift
sev = fc.severity_at(0.0067)
check("Severity at drift=0.0067 = moderate", sev == "moderate", sev)

# ============================================================
# 6) Loss estimator
# ============================================================
print("\n[6] Loss estimator")
le = LossEstimator(fc)
out = le.loss_given_edp(0.02)   # 2% drift
check("Expected repair cost > 0", out["expected_cost"] > 1e4,
      f"E[cost] = USD {out['expected_cost']:,.0f}")
check("Expected time grows with damage",
      out["expected_time_days"] > 5,
      f"E[time] = {out['expected_time_days']:.1f} d")

# ============================================================
# 7) Hazard curve fit and queries
# ============================================================
print("\n[7] Hazard curve")
# Synthetic data: lambda(0.1) = 0.05, lambda(0.5) = 0.001
imv = np.array([0.05, 0.1, 0.2, 0.5, 1.0])
lamv = np.array([0.20, 0.05, 0.01, 0.001, 1e-4])
hc = HazardCurve.fit(imv, lamv)
check("Fit produces positive k0, k > 1",
      hc.k > 1 and hc.k0 > 0,
      f"k = {hc.k:.2f}, k0 = {hc.k0:.3e}")
# 475-yr return period IM should be in 0.1-1g range
im_475 = hc.im_at_return_period(475)
check("IM at 475-yr in (0.05, 2.0) g",
      0.05 < im_475 < 2.0, f"IM_475 = {im_475:.3f} g")

# Expected annual loss given a simple linear edp(IM) = 0.04*IM
def edp_vs_im(im): return 0.04 * im
result = le.expected_annual_loss(edp_vs_im, hc)
check("EAL is finite and positive",
      np.isfinite(result["EAL"]) and result["EAL"] > 0,
      f"EAL = USD {result['EAL']:,.2f}/yr")

# ============================================================
# 8) Section calculator
# ============================================================
print("\n[8] Section calculator")
# Rectangular b x h known: I = b h^3 / 12, S = b h^2 / 6
r = Rectangular.section(b=0.30, h=0.50)
expected_I = 0.30 * 0.50**3 / 12
expected_S = 0.30 * 0.50**2 / 6
check("Rect I matches b h^3 /12", abs(r.I_x - expected_I) < 1e-9,
      f"I = {r.I_x:.5e}")
check("Rect S matches b h^2 /6", abs(r.S_x - expected_S) < 1e-9,
      f"S = {r.S_x:.5e}")
# Circular d=0.5: A = pi d^2/4, I = pi d^4 / 64
c = Circular.section(d=0.5)
check("Circle area = pi d^2 / 4", abs(c.A - np.pi*0.25/4) < 1e-9, f"A={c.A:.5e}")
# Hollow circular sanity
hc_sec = HollowCircular.section(d_outer=0.5, thickness=0.01)
check("Hollow circle area < solid", hc_sec.A < c.A, f"A_hollow={hc_sec.A:.5e}")
# Hollow rectangular: outer 0.3x0.5 minus inner
hrec = HollowRectangular.section(0.30, 0.50, thickness=0.01)
check("Hollow rect area positive", hrec.A > 0 and hrec.A < r.A, f"A_hollow_rec={hrec.A:.5e}")
# IShape: W14x90-ish proportions
i_sec = IShape.section(b_f=0.36, t_f=0.018, h=0.36, t_w=0.011)
check("I-shape area = 2 b_f t_f + t_w (h-2 t_f)",
      abs(i_sec.A - (2*0.36*0.018 + 0.011*(0.36 - 2*0.018))) < 1e-9,
      f"A={i_sec.A:.5e}")
# T-shape
t_sec = TShape.section(b_f=0.3, t_f=0.05, b_w=0.10, h_w=0.30)
check("T-shape I positive", t_sec.I_x > 0, f"I={t_sec.I_x:.5e}")

# ============================================================
# 9) ETABSLink - graceful unavailable
# ============================================================
print("\n[9] ETABS live link — graceful unavailable")
link = ETABSLink()
# Whether available or not, calling these must not raise.
periods = link.modal_periods()
drifts = link.storey_drifts()
check("ETABSLink degrades gracefully when ETABS not running",
      link.available in (True, False) and (periods is None or hasattr(periods, '__iter__')),
      f"available={link.available}")

print("\n" + "=" * 50)
print(f"Fails: {FAILS if FAILS else 'NONE'}")
print("=" * 50)
sys.exit(1 if FAILS else 0)
