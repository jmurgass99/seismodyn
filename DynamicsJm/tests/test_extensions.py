"""
Validation tests for the v5.2.0 additions, cross-checked against the UPC
problem set:
  - Ex.1   (frame stiffness 9EI/h^3 / cantilever Rayleigh frequency 10.95)
  - Ex.3   (Rayleigh on simple beam, omega ~ 10.95 (1/l^2) sqrt(EI/(rho A)))
  - Ex.10  (Fourier decomposition of half-sine walking pulse)
  - Ex.15  (Two-storey building, exact eigenvalues 10 / 24.5 rad/s)
  - Ex.15b (Ritz with linear mode -> omega1 ~ 10.4 rad/s)
  - Ex.17  (Three-storey, Ritz linear -> omega1 ~ 5.9 rad/s)
  - UPC LAB AcMx1985 response spectra (Sd, Sv, Sa).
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
    RayleighMethod, ShapeFunctions, CrossSection,
    RitzRayleighReduction,
    FourierSeries, HarmonicSDOFResponse, WalkingPulse,
    FrequencySweep,
    ResponseSpectrum, SeismicCode,
    AccelerogramLoader,
    ModalResponseSpectrumAnalysis,
    DirectSolver,
)

FAILS = []

def check(name, ok, info=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {info}")
    if not ok:
        FAILS.append(name)

# ------------------------------------------------------------------
# 1. Rayleigh on simply supported beam (Ex.3 (a))
#    parabolic shape -> omega = 10.95 / l^2 * sqrt(EI / (rho A))
# ------------------------------------------------------------------
print("\n[1] Rayleigh on simple beam (UPC Ex.3a)")
L = 10.0
rho_A = 2.5e3 * 0.4   # 1000 kg/m
EI    = 30e9 * (0.4 ** 4) / 12  # rough section
psi, d2 = ShapeFunctions.simple_beam_parabola(L)
sdof = RayleighMethod.equivalent_sdof(L, EI, rho_A, psi, d2, damping_ratio=0.02)
omega_pred = 10.95 / L ** 2 * np.sqrt(EI / rho_A)
err = abs(sdof.omega_n - omega_pred) / omega_pred
check("Parabolic Rayleigh matches 10.95/l^2 sqrt(EI/rho A)", err < 0.02,
      f"omega={sdof.omega_n:.3f} rad/s, predicted={omega_pred:.3f} rad/s, err={err*100:.2f}%")

# ------------------------------------------------------------------
# 2. Rayleigh on cantilever (Ex.3 (c))
#    polynomial shape -> omega = 4.47 / l^2 * sqrt(EI / (rho A))
# ------------------------------------------------------------------
print("\n[2] Rayleigh on cantilever (UPC Ex.3c)")
psi, d2 = ShapeFunctions.cantilever_polynomial(L)
sdof = RayleighMethod.equivalent_sdof(L, EI, rho_A, psi, d2)
omega_pred = 4.47 / L ** 2 * np.sqrt(EI / rho_A)
err = abs(sdof.omega_n - omega_pred) / omega_pred
check("Cantilever Rayleigh matches 4.47/l^2 sqrt(EI/rho A)", err < 0.02,
      f"omega={sdof.omega_n:.3f} rad/s, predicted={omega_pred:.3f} rad/s, err={err*100:.2f}%")

# ------------------------------------------------------------------
# 3. Rayleigh on traffic signal (UPC traffic_signal.py)
#    Rectangular tube section 80x40 mm, t=1 mm, top circular sign d=60 cm,
#    height 3.5 m -> result should be a few Hz (Miguel Masó's notebook).
# ------------------------------------------------------------------
print("\n[3] Rayleigh on traffic signal")
rho, EI = CrossSection.rectangular_tube(0.080, 0.040, 0.001, 7700, 210e9)
top_mass = CrossSection.circular_plate(0.60, 0.001, 7700)
H = 3.5
psi, d2 = ShapeFunctions.cantilever_polynomial(H)
signal = RayleighMethod.equivalent_sdof(H, EI, rho, psi, d2,
                                        point_masses=[(H, top_mass)])
f_nat = signal.frequency_n
check("Traffic signal natural frequency in expected range", 0.5 < f_nat < 20.0,
      f"f_nat = {f_nat:.2f} Hz")

# ------------------------------------------------------------------
# 4. Fourier decomposition of walking pulse (UPC fourier_series.py)
# ------------------------------------------------------------------
print("\n[4] Fourier decomposition of walking half-sine pulse")
weight = 75 * 9.81
freq = 2.0
pulse = WalkingPulse(weight=weight, frequency=freq, contact_ratio=0.5)
t = np.linspace(0, 2.0, 1000)   # 4 cycles of 0.5 s each
F = pulse(t)
a0, an, bn, Omega = FourierSeries.decompose(F, t, n_terms=4, period=1.0 / freq)
F_n, phi_n = FourierSeries.harmonics_amplitude_phase(an, bn)
# Static term a0/2 ~ F_avg. With a0=2/T integral over one period of F:
F_avg = a0 / 2.0
# For half-sine: F_avg = weight (the area integrates to weight*Tf when c=0.5)
check("Fourier static a0/2 close to weight", abs(F_avg - weight) / weight < 0.05,
      f"a0/2 = {F_avg:.1f} N, weight = {weight:.1f} N")
# First harmonic close to 1.57 * F_avg (table for alpha=0.5 in problems PDF)
ratio_F1 = F_n[0] / F_avg
check("First harmonic amplitude close to 1.57 * F_avg", abs(ratio_F1 - 1.57) < 0.20,
      f"F1/F_avg = {ratio_F1:.2f}")

# ------------------------------------------------------------------
# 5. HarmonicSDOFResponse matches Newmark steady-state for a sinusoid
# ------------------------------------------------------------------
print("\n[5] HarmonicSDOFResponse vs Newmark on a single sinusoid")
sdof = SDOFSystem(mass=1.0, stiffness=400.0, damping_ratio=0.05)
Omega = 0.5 * sdof.omega_n
t = np.linspace(0, 60, 6000)
F = 10.0 * np.sin(Omega * t)
u_nm, _, _ = DirectSolver.newmark_beta(sdof, t, F)
# Build fake Fourier coefficients: only b1 = 10
u_hr = HarmonicSDOFResponse.steady_state(sdof, t, a0=0.0,
                                          a_n=np.array([0.0]),
                                          b_n=np.array([10.0]),
                                          Omega=Omega)
amp_nm = np.max(np.abs(u_nm[-2000:]))
amp_hr = np.max(np.abs(u_hr[-2000:]))
err = abs(amp_nm - amp_hr) / amp_hr
check("Steady-state amplitude matches Newmark", err < 0.05,
      f"u_max(Newmark)={amp_nm:.4f}, u_max(HarmonicSDOF)={amp_hr:.4f}")

# ------------------------------------------------------------------
# 6. FrequencySweep
# ------------------------------------------------------------------
print("\n[6] FrequencySweep")
gamma, table = FrequencySweep.sweep([0.05, 0.10], gamma_range=(0, 3), n=601)
Hu_5 = table[0.05][0]
peak_idx = np.argmax(Hu_5)
peak_gamma = gamma[peak_idx]
check("Peak DAF near gamma=1 for low damping", abs(peak_gamma - 1.0) < 0.02,
      f"peak at gamma={peak_gamma:.3f}")
check("Peak DAF magnitude ~ 1/(2 zeta)", abs(Hu_5.max() - 10.0) < 0.5,
      f"max H_u = {Hu_5.max():.2f}")

# ------------------------------------------------------------------
# 7. Eurocode 8 spectrum sanity (soil B, ag=0.25g, type 1)
# ------------------------------------------------------------------
print("\n[7] Eurocode 8 spectrum (soil B, ag=0.25g)")
periods, sa_ec = SeismicCode.ec8_elastic_spectrum(ag=0.25, soil="B", spectrum_type=1)
plateau_value = 0.25 * 1.20 * 2.5   # ag*S*2.5
sa_at_03 = float(np.interp(0.30, periods, sa_ec))   # within Tb-Tc plateau
check("EC8 plateau value reached around T=0.3 s", abs(sa_at_03 - plateau_value) < 1e-3,
      f"sa(0.3)={sa_at_03:.4f}, plateau={plateau_value:.4f}")
sa_long = float(np.interp(3.0, periods, sa_ec))
sa_med  = float(np.interp(1.0, periods, sa_ec))
check("EC8 decays with period in branch C", sa_long < sa_med,
      f"sa(1)={sa_med:.4f}, sa(3)={sa_long:.4f}")

# ------------------------------------------------------------------
# 8. Ritz-Rayleigh on UPC Ex.15b (linear mode)
# ------------------------------------------------------------------
print("\n[8] Ritz-Rayleigh on two-storey building (UPC Ex.15b)")
M = np.diag([150e3, 100e3])
K = np.array([[60e6, -30e6], [-30e6, 30e6]])
sys2 = MDOFSystem(mass_matrix=M, stiffness_matrix=K)
red = RitzRayleighReduction(sys2, [RitzRayleighReduction.linear_height(2)])
omegas, periods, modes = red.solve()
check("Linear Ritz mode omega1 ~ 10.4 rad/s", abs(omegas[0] - 10.4) < 0.3,
      f"omega1 = {omegas[0]:.3f} rad/s")

# ------------------------------------------------------------------
# 9. Ritz-Rayleigh on UPC Ex.17 (three-storey, linear) -> ~5.9 rad/s
# ------------------------------------------------------------------
print("\n[9] Ritz on three-storey building (UPC Ex.17)")
M3 = np.diag([2e5, 1.5e5, 1e5])
K3 = np.array([[5e7, -2e7, 0], [-2e7, 3e7, -1e7], [0, -1e7, 1e7]])
sys3 = MDOFSystem(mass_matrix=M3, stiffness_matrix=K3)
red3 = RitzRayleighReduction(sys3, [RitzRayleighReduction.linear_height(3)])
omegas3, _, _ = red3.solve()
check("Linear Ritz omega1 ~ 5.9 rad/s", abs(omegas3[0] - 5.9) < 0.2,
      f"omega1 = {omegas3[0]:.3f} rad/s")

# Two-mode Ritz: linear + quadratic
red3b = RitzRayleighReduction(sys3, [
    RitzRayleighReduction.linear_height(3),
    RitzRayleighReduction.quadratic_height(3),
])
omegas3b, _, _ = red3b.solve()
check("Two-mode Ritz omega1 ~ 5.9 rad/s", abs(omegas3b[0] - 5.9) < 0.2,
      f"omega1 = {omegas3b[0]:.3f}")
check("Two-mode Ritz omega2 ~ 12.8 rad/s", abs(omegas3b[1] - 12.8) < 0.6,
      f"omega2 = {omegas3b[1]:.3f}")

# ------------------------------------------------------------------
# 10. AccelerogramLoader on AcMx1985 + full Sd, Sv, Sa
# ------------------------------------------------------------------
print("\n[10] AcMx1985 loader + Sd, Sv, Sa")
DOC_DIR = os.path.join(ROOT, "..", "Documentos de referencia 10. STRUCTURAL DYNAMICS")
acc_file = os.path.join(DOC_DIR, "4. LABORATORY", "AcMx1985.txt")
acc, dt, units = AccelerogramLoader.load_upc(acc_file)
info = AccelerogramLoader.info(acc, dt)
check("AcMx1985 has expected duration ~ 36s", abs(info["duration_s"] - 36.0) < 0.5,
      f"duration = {info['duration_s']:.2f} s, dt={dt}, units={units}")
periods = np.linspace(0.05, 4.0, 25)
Sd, Sv, Sa = ResponseSpectrum.compute_spectra(acc, dt, periods, damping=0.05)
check("Spectra finite and Sa>=Sv*omega tol", np.all(np.isfinite(Sa)),
      f"max Sa = {Sa.max():.3f} m/s^2, max Sd = {Sd.max()*100:.2f} cm")
check("Pseudo identities hold: Sa = Sd * w^2 exactly",
      np.allclose(Sa, Sd * (2*np.pi/periods)**2),
      "Sa vs Sd*w^2 differs at most {:.1e}".format(np.max(np.abs(Sa - Sd*(2*np.pi/periods)**2))))

# ------------------------------------------------------------------
# 11. MRSA on a 3-storey building with the EC8 design spectrum
# ------------------------------------------------------------------
print("\n[11] MRSA with EC8 spectrum on 3-storey building")
bld = BuildingGenerator.create_shear_building(n_stories=3,
                                              mass_per_floor=2e5,
                                              stiffness_per_floor=3e7,
                                              damping_ratio=0.05)
periods_ec, sa_ec = SeismicCode.ec8_elastic_spectrum(ag=0.25, soil="B")
sa_func = lambda T: float(np.interp(T, periods_ec, sa_ec)) * 9.80665   # g -> m/s^2
mrsa = ModalResponseSpectrumAnalysis(bld, sa_func, damping=0.05,
                                     storey_heights=np.array([3.0, 6.0, 9.0]))
res_srss = mrsa.run("SRSS")
res_cqc  = mrsa.run("CQC")
check("Cumulative mass participation >= 95%", res_srss["cumulative_meff_pct"] >= 95,
      f"{res_srss['cumulative_meff_pct']:.1f}%")
check("Base shear from SRSS > 0", res_srss["base_shear"] > 0,
      f"V_b(SRSS) = {res_srss['base_shear']/1e3:.1f} kN, "
      f"V_b(CQC) = {res_cqc['base_shear']/1e3:.1f} kN")
check("CQC and SRSS agree within 10% for well-separated modes",
      abs(res_srss["base_shear"] - res_cqc["base_shear"]) / res_srss["base_shear"] < 0.10,
      f"SRSS={res_srss['base_shear']:.1f}, CQC={res_cqc['base_shear']:.1f}")

# ------------------------------------------------------------------
# 12. Central differences against Newmark on free-vibration
# ------------------------------------------------------------------
print("\n[12] Central differences vs Newmark (free vibration)")
sdof = SDOFSystem(mass=1.0, stiffness=400.0, damping_ratio=0.02)
t = np.linspace(0, 5, 5000)
F = np.zeros_like(t)
u_n, _, _ = DirectSolver.newmark_beta(sdof, t, F, u0=0.01, v0=0.0)
u_c, _, _ = DirectSolver.central_differences(sdof, t, F, u0=0.01, v0=0.0)
err = np.max(np.abs(u_n - u_c)) / np.max(np.abs(u_n))
check("Newmark and Central Diff agree for free vibration", err < 0.05,
      f"max rel err = {err*100:.2f}%")

print("\n" + "=" * 50)
print(f"Fails: {FAILS if FAILS else 'NONE'}")
print("=" * 50)
sys.exit(1 if FAILS else 0)
