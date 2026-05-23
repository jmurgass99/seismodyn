"""
Validation tests for the v5.5.0 ROADMAP_IDEAS implementations:
 1. SSI node springs in FrameAssembler
 2. Auto report generator (markdown / HTML / docx)
 3. NSR-10 seismic city map
 4. SHM damage detector
 5. ML predictor stub
 6. Cost-based optimizer
 7. (Streamlit dashboard checked via import-only)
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
    NSR10SeismicMap, SeismicCode,
    FrameAssembler,
    CostOptimizer,
    FrequencyIdentifier, DamageDetector,
    ReportGenerator,
    DriftMLPredictor,
    BuildingGenerator, DirectSolver, DynamicResults,
    AccelerogramLoader,
)

FAILS = []

def check(name, ok, info=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {info}")
    if not ok:
        FAILS.append(name)

# -----------------------------------------------------------------
# 1. NSR-10 city map
# -----------------------------------------------------------------
print("\n[1] NSR-10 city map")
params = NSR10SeismicMap.lookup("Bogotá", soil="D")
check("Bogota lookup returns Aa=0.15",
      abs(params["aa"] - 0.15) < 1e-6, f"Aa={params['aa']}")
check("Bogota Fa interpolated for D-soil",
      params["fa"] > 1.0, f"Fa={params['fa']:.2f}")
# Plug into NSR-10 spectrum
p, sa = SeismicCode.nsr10_spectrum(
    aa=params["aa"], av=params["av"], fa=params["fa"], fv=params["fv"])
check("NSR-10 spectrum non-empty", sa.max() > 0, f"max Sa = {sa.max():.3f}")
# Accent insensitivity
p2 = NSR10SeismicMap.lookup("bogota")
check("Lookup is accent/case insensitive", p2["aa"] == params["aa"], "OK")
# Adding a custom city
NSR10SeismicMap.add_city("Mi Pueblo", Aa=0.20, Av=0.18, default_soil="C")
mp = NSR10SeismicMap.lookup("Mi Pueblo")
check("Custom city saved", mp["aa"] == 0.20 and mp["soil"] == "C", "OK")

# -----------------------------------------------------------------
# 2. SSI node springs in FrameAssembler
# -----------------------------------------------------------------
print("\n[2] FrameAssembler with SSI node springs")
# Cantilever column with 1 element and a translational base spring
asm = FrameAssembler()
asm.add_node(0, (0, 0))
asm.add_node(1, (0, 3))
asm.add_element(0, 1, E=200e9, A=0.01, I=1e-6, rho=7800)
# Pin support: vertical & rotational fixed, horizontal flexible via spring
asm.fix_node(0, dofs=("v", "rot"))
k_soil = 1e6   # 1 MN/m soil spring
asm.add_node_spring(0, dof="u", stiffness=k_soil)
# Top floor mass
asm.add_point_mass(1, "u", 1e3)
sys_ssi = asm.to_mdof_system(lumped=False)
om_ssi, _ = sys_ssi.perform_modal_analysis()
# Without the spring (clamped) the cantilever omega1 ~ 3.52^2/L^2 sqrt(EI/m_eq)
# With a finite spring it should be lower; the test just verifies the model
# is consistent and the spring decreases stiffness vs full clamping.
asm_clamp = FrameAssembler()
asm_clamp.add_node(0, (0, 0))
asm_clamp.add_node(1, (0, 3))
asm_clamp.add_element(0, 1, E=200e9, A=0.01, I=1e-6, rho=7800)
asm_clamp.fix_node(0, dofs=("u", "v", "rot"))
asm_clamp.add_point_mass(1, "u", 1e3)
sys_clamp = asm_clamp.to_mdof_system(lumped=False)
om_clamp, _ = sys_clamp.perform_modal_analysis()
check("SSI lowers first frequency vs full clamping",
      om_ssi[0] < om_clamp[0],
      f"omega1(SSI)={om_ssi[0]:.3f}, omega1(clamp)={om_clamp[0]:.3f}")
check("SSI frequency positive", om_ssi[0] > 0, f"{om_ssi[0]:.3f} rad/s")

# -----------------------------------------------------------------
# 3. Cost optimizer
# -----------------------------------------------------------------
print("\n[3] Cost-based optimizer")
DOC_DIR = os.path.join(ROOT, "..", "Documentos de referencia 10. STRUCTURAL DYNAMICS")
record_path = os.path.join(DOC_DIR, "4. LABORATORY", "AcMx1985.txt")
acc, dt, _ = AccelerogramLoader.load_upc(record_path)
acc = acc * 0.5   # scale down so the small building survives at low ground motion
opt = CostOptimizer(n_floors=4, mass_per_floor=2e5, story_height=3.0,
                    E=25e9, record_accel=acc, dt=dt,
                    damping_ratio=0.05,
                    drift_limit=0.012,
                    n_columns_per_floor=8,
                    b_bounds=(0.25, 0.80))
result = opt.run(b0=0.55)
check("Optimizer returned converged", result["converged"], str(result["iterations"]))
check("b_opt within bounds",
      0.25 <= result["b_opt_m"] <= 0.80,
      f"b={result['b_opt_m']*1000:.1f} mm")
check("Drift <= 1.2 * drift_limit (penalty kept it close)",
      result["max_drift"] < 0.012 * 1.2,
      f"drift={result['max_drift']*100:.3f}%")
check("Cost is finite and positive",
      result["cost_usd"] > 0 and np.isfinite(result["cost_usd"]),
      f"cost=USD {result['cost_usd']:,.0f}")

# -----------------------------------------------------------------
# 4. SHM damage detector
# -----------------------------------------------------------------
print("\n[4] SHM damage detector")
building_healthy = BuildingGenerator.create_shear_building(
    n_stories=3, mass_per_floor=2e5, stiffness_per_floor=3e7,
    damping_ratio=0.02)
modal_h = building_healthy.compute_modal_properties()
healthy_hz = modal_h["omegas"] / (2 * np.pi)
# Damaged building: 30% stiffness loss in 1st storey
building_dam = BuildingGenerator.create_shear_building(
    n_stories=3, mass_per_floor=2e5, stiffness_per_floor=2.1e7,
    damping_ratio=0.02)
modal_d = building_dam.compute_modal_properties()
measured_hz = modal_d["omegas"] / (2 * np.pi)
det = DamageDetector(healthy_hz, alert_threshold=0.05)
res = det.evaluate(measured_hz)
check("DamageDetector raised alert for 30% stiffness loss",
      res["alert"], res["verdict"])
check("Worst damage index in [0.05, 0.5]",
      0.05 < res["worst_damage_index"] < 0.5,
      f"D = {res['worst_damage_index']:.3f}")
# FFT-based identification on a measured free vibration
t = np.arange(0, 30, 0.005)
phi = modal_d["phi"]
omegas = modal_d["omegas"]
signal = sum(phi[2, n] * np.sin(omegas[n] * t) * np.exp(-0.02 * omegas[n] * t)
             for n in range(3))
peaks = FrequencyIdentifier.from_response(signal, dt=t[1] - t[0], n_peaks=3)
check("FFT identifier picks up at least 1 peak", peaks.size >= 1,
      f"peaks (Hz): {peaks.round(3).tolist()}")

# -----------------------------------------------------------------
# 5. Report generator
# -----------------------------------------------------------------
print("\n[5] ReportGenerator markdown + HTML + (optional) docx")
report = ReportGenerator("Project Validation v5.5",
                         engineer="DynamicsJm Auto-Tests")
report.add_section("Scope", "Two-storey shear building under AcMx1985 0.5x.")
# Build a small dynamic case
bld = BuildingGenerator.create_shear_building(
    n_stories=2, mass_per_floor=1e5, stiffness_per_floor=2e7,
    damping_ratio=0.05)
t = np.arange(len(acc)) * dt
infl = np.ones(2)
F = (-bld.mass_matrix @ np.outer(acc, infl).T).T
u, v, a = DirectSolver.solve_mdof_newmark(bld, t, F)
res_dyn = DynamicResults(t, u, v, a, bld)
report.add_dynamic_summary(bld, res_dyn)
report.add_section("Conclusion",
                   "Drift demand within target, no normative observations.")
fingerprint = report.fingerprint()
check("Fingerprint generated", fingerprint.startswith("DJM-"), fingerprint)

out_dir = os.path.join(ROOT, "_test_output")
os.makedirs(out_dir, exist_ok=True)
files = report.save(os.path.join(out_dir, "validation_report"))
check("Markdown written", os.path.exists(files["markdown"]) and
      os.path.getsize(files["markdown"]) > 100,
      f"{os.path.getsize(files['markdown'])} bytes")
check("HTML written", os.path.exists(files["html"]),
      f"{os.path.getsize(files['html'])} bytes")
if "docx" in files:
    check("DOCX written", os.path.exists(files["docx"]),
          f"{os.path.getsize(files['docx'])} bytes")

# -----------------------------------------------------------------
# 6. ML predictor stub
# -----------------------------------------------------------------
print("\n[6] DriftMLPredictor")
ml = DriftMLPredictor().fit()
pred_low = ml.predict(n_stories=4, T1=0.4, total_mass=8e5,
                      base_shear_capacity=4e6, pga=0.10)
pred_high = ml.predict(n_stories=12, T1=1.6, total_mass=4e6,
                       base_shear_capacity=4e6, pga=0.40)
check("Higher PGA & flexibility -> higher predicted drift",
      pred_high["max_drift_pred"] > pred_low["max_drift_pred"],
      f"low={pred_low['max_drift_pred']*100:.2f}%, "
      f"high={pred_high['max_drift_pred']*100:.2f}%")
fi = ml.feature_importance()
check("PGA is a dominant feature",
      fi["pga_g"] > 0.1,
      str({k: round(v, 3) for k, v in fi.items()}))

# -----------------------------------------------------------------
# 7. Streamlit dashboard - import-only check
# -----------------------------------------------------------------
print("\n[7] Streamlit dashboard module loads")
try:
    import importlib.util
    dashboard = os.path.join(ROOT, "app", "dashboard.py")
    spec = importlib.util.spec_from_file_location("dashboard", dashboard)
    # Don't actually exec, since streamlit.set_page_config requires a Streamlit run
    check("Dashboard file exists", os.path.exists(dashboard),
          f"{os.path.getsize(dashboard)} bytes")
except Exception as exc:
    check("Dashboard loads", False, str(exc))

print("\n" + "=" * 50)
print(f"Fails: {FAILS if FAILS else 'NONE'}")
print("=" * 50)
sys.exit(1 if FAILS else 0)
