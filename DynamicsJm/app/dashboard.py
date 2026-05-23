"""
DynamicsJm full-feature dashboard.

Run with:
    python -m streamlit run app/dashboard.py
"""
import os
import sys
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import streamlit as st
except ImportError:
    print("Run with: python -m streamlit run app/dashboard.py")
    raise SystemExit(1)

from dynamicsjm import (
    BuildingGenerator, DirectSolver,
    DynamicResults,
    SeismicCode, ResponseSpectrum, ModalResponseSpectrumAnalysis,
    AccelerogramLoader,
    RayleighMethod, ShapeFunctions, CrossSection,
    FrequencySweep,
    Pulse, ShockSpectrum,
    InelasticSpectrum,
    ContinuousBeam, MovingLoadOnBeam,
    NonlinearSDOF,
    DamageDetector,
    CostOptimizer,
    DriftMLPredictor,
    ReportGenerator,
    TechnicalReview, InterventoriaReviewEngine,
    IncrementalDynamicAnalysis,
)
from dynamicsjm.seismology.nsr10_map import NSR10SeismicMap
import dynamicsjm
from dynamicsjm._brand import NAME as BRAND_NAME, SLUG as BRAND_SLUG

st.set_page_config(page_title=BRAND_NAME, layout="wide",
                   initial_sidebar_state="expanded")

# ------------------------------------------------------------------
# Sidebar - common building definition + record source
# ------------------------------------------------------------------
with st.sidebar:
    st.title(BRAND_NAME)
    st.caption(f"v{dynamicsjm.__version__} - Structural Dynamics Suite")
    st.divider()

    st.header("Global building")
    n_stories = st.slider("Number of stories", 1, 25, 5, key="g_ns")
    mass = st.number_input("Mass per floor [kg]",
                           min_value=50_000.0, max_value=1_000_000.0,
                           value=200_000.0, step=10_000.0, format="%.0f",
                           key="g_m")
    stiff = st.number_input("Inter-storey stiffness [N/m]",
                            min_value=1.0e6, max_value=1.0e9,
                            value=5.0e7, step=1.0e6, format="%.0f",
                            key="g_k")
    zeta = st.slider("Damping ratio", 0.0, 0.20, 0.05, step=0.01, key="g_z")

    st.divider()
    st.caption(
        "Built building is shared across all tabs. Customise per-tab inputs "
        "inside each section."
    )

# Shared building object
building = BuildingGenerator.create_shear_building(
    n_stories=n_stories, mass_per_floor=mass,
    stiffness_per_floor=stiff, damping_ratio=zeta)
modal = building.compute_modal_properties()

DOC_DIR = os.path.join(ROOT, "..", "Documentos de referencia 10. STRUCTURAL DYNAMICS")
RECORD_PATH = os.path.join(DOC_DIR, "4. LABORATORY", "AcMx1985.txt")


def load_record():
    if os.path.exists(RECORD_PATH):
        return AccelerogramLoader.load_upc(RECORD_PATH)
    return None, None, None


# ------------------------------------------------------------------
# Tabs - one per major DynamicsJm module
# ------------------------------------------------------------------
TABS = [
    "Overview",        # 0
    "Modal & MRSA",    # 1
    "Time-history",    # 2
    "Frequency sweep", # 3
    "Pulses & shock",  # 4
    "Inelastic spectra",  # 5
    "Rayleigh & continuum", # 6
    "Moving loads",    # 7
    "Hysteresis (NL)", # 8
    "SHM (damage)",    # 9
    "Cost optimiser",  # 10
    "ML predictor",    # 11
    "Audit & report",  # 12
    "IDA",             # 13
]
tabs = st.tabs(TABS)

# ============================================================
# Tab 0 - Overview
# ============================================================
with tabs[0]:
    st.title(f"{BRAND_NAME} Suite")
    st.subheader("Structural dynamics + seismic engineering toolkit")
    st.markdown(
        f"""
This dashboard is a thin UI over the {BRAND_NAME} library (`v{dynamicsjm.__version__}`).
Every tab is wired to a different module. The sidebar holds the global
building definition used by most tabs.

**Capability matrix:**

| Module | What it does |
|---|---|
| `systems` | SDOF, MDOF, **NonlinearSDOF**, continuous beams, axial bars |
| `solvers` | Newmark-β, **Wilson-θ**, **HHT-α**, Central Differences, Duhamel |
| `seismology` | Sd/Sv/Sa, NSR-10, ASCE 7, **Eurocode 8**, **R-µ-T inelastic**, Fourier, shock spectrum |
| `methods` | Rayleigh, **Ritz-Rayleigh**, **Static condensation (Guyan)**, **Caughey damping** |
| `continuum` | Exact Euler-Bernoulli beams, axial bars, **moving-load solver** |
| `fem` | 2D beam-column elements + `FrameAssembler` with **SSI springs** |
| `analysis` | StructuralDiagnosis, Technical Review (fingerprint), Interventoría, **IDA**, MRSA SRSS/CQC, **SHM**, **ML predictor** |
| `utils` | FFT, Butterworth, baseline correction, **Cost optimizer**, **Auto report (MD/HTML/DOCX)**, accelerogram loader |
""")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stories", n_stories)
    c2.metric("Mass/floor", f"{mass/1e3:.0f} t")
    c3.metric("T₁", f"{modal['periods'][0]:.3f} s")
    c4.metric("Cumulative meff", f"{sum(modal['meff_percentage']):.1f} %")


# ============================================================
# Tab 1 - Modal analysis + MRSA
# ============================================================
with tabs[1]:
    st.header("Modal Response Spectrum Analysis (SRSS / CQC)")
    cleft, cright = st.columns([1, 1])

    with cleft:
        st.subheader("Modal properties")
        df = pd.DataFrame({
            "Mode":   range(1, n_stories + 1),
            "T [s]":  [f"{t:.3f}" for t in modal["periods"]],
            "ω [rad/s]": [f"{o:.3f}" for o in modal["omegas"]],
            "meff %": [f"{p:.1f}" for p in modal["meff_percentage"]],
        })
        st.dataframe(df, hide_index=True, use_container_width=True)

        st.subheader("Seismic input")
        src = st.radio("Spectrum source",
                       ("NSR-10 (Colombia)", "Eurocode 8", "ASCE 7-22",
                        "AcMx1985 record"),
                       key="t1_src")
        sa_fn, p_disp, sa_disp = None, None, None
        if src == "NSR-10 (Colombia)":
            city = st.selectbox("City", NSR10SeismicMap.cities(), index=0)
            soil = st.selectbox("Soil type", ["A", "B", "C", "D", "E"], index=3)
            params = NSR10SeismicMap.lookup(city, soil=soil)
            p_disp, sa_disp = SeismicCode.nsr10_spectrum(
                aa=params["aa"], av=params["av"],
                fa=params["fa"], fv=params["fv"])
            sa_fn = lambda T: float(np.interp(T, p_disp, sa_disp)) * 9.80665
            st.success(f"Aa={params['aa']}, Av={params['av']}, "
                       f"Fa={params['fa']:.2f}, Fv={params['fv']:.2f}")
        elif src == "Eurocode 8":
            ag = st.number_input("ag [g]", 0.05, 0.5, 0.25, step=0.01)
            soil_ec = st.selectbox("Soil class", ["A", "B", "C", "D", "E"], index=1)
            p_disp, sa_disp = SeismicCode.ec8_elastic_spectrum(ag=ag, soil=soil_ec)
            sa_fn = lambda T: float(np.interp(T, p_disp, sa_disp)) * 9.80665
        elif src == "ASCE 7-22":
            sds = st.number_input("Sds", 0.1, 1.5, 0.5, step=0.05)
            sd1 = st.number_input("Sd1", 0.05, 1.0, 0.3, step=0.05)
            p_disp, sa_disp = SeismicCode.asce7_spectrum(sds=sds, sd1=sd1)
            sa_fn = lambda T: float(np.interp(T, p_disp, sa_disp)) * 9.80665
        else:
            acc, dt, units = load_record()
            if acc is not None:
                st.info(f"AcMx1985 loaded ({len(acc)} samples, dt={dt}s, units={units})")
                periods = np.linspace(0.05, 4.0, 30)
                Sd, Sv, Sa = ResponseSpectrum.compute_spectra(
                    acc, dt, periods, damping=zeta)
                sa_fn = lambda T: float(np.interp(T, periods, Sa))
                p_disp, sa_disp = periods, Sa / 9.80665

    with cright:
        if sa_fn is not None:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot(p_disp, sa_disp)
            ax.set_xlabel("T [s]"); ax.set_ylabel("Sa / g"); ax.grid(True)
            st.pyplot(fig); plt.close(fig)

    if sa_fn is not None:
        heights = np.arange(1, n_stories + 1) * 3.0
        mrsa = ModalResponseSpectrumAnalysis(building, sa_fn, damping=zeta,
                                             storey_heights=heights)
        combo = st.radio("Modal combination", ("SRSS", "CQC"), horizontal=True)
        res = mrsa.run(combo)
        a, b, c, d = st.columns(4)
        a.metric("Base shear", f"{res['base_shear']/1e3:,.1f} kN")
        b.metric("Top disp.", f"{res['u_comb'][-1]*1000:,.2f} mm")
        c.metric("OT moment", f"{res['overturning_moment']/1e3:,.1f} kN.m")
        d.metric("Cum. meff", f"{res['cumulative_meff_pct']:.1f} %")

        figR, axR = plt.subplots(1, 2, figsize=(10, 4))
        floors = np.arange(1, n_stories + 1)
        axR[0].plot(res["u_comb"] * 1000, floors, "o-")
        axR[0].set_xlabel("Disp. [mm]"); axR[0].set_ylabel("Floor")
        axR[0].set_title(f"Disp. ({combo})"); axR[0].grid(True)
        axR[1].plot(res["V_comb"] / 1e3, floors, "s-", color="orange")
        axR[1].set_xlabel("Storey shear [kN]")
        axR[1].set_title("Shear envelope"); axR[1].grid(True)
        st.pyplot(figR); plt.close(figR)


# ============================================================
# Tab 2 - Time-history (Newmark on the actual record)
# ============================================================
with tabs[2]:
    st.header("Time-history seismic analysis")
    acc, dt, units = load_record()
    if acc is None:
        st.warning("AcMx1985 record not available.")
    else:
        scale = st.slider("Record amplitude scale", 0.1, 3.0, 1.0, step=0.1)
        acc_s = acc * scale
        t = np.arange(len(acc_s)) * dt
        infl = np.ones(n_stories)
        F = (-building.mass_matrix @ np.outer(acc_s, infl).T).T
        u, v, a = DirectSolver.solve_mdof_newmark(building, t, F)
        res_dyn = DynamicResults(t, u, v, a, building)
        summary = res_dyn.get_max_summary()

        c1, c2, c3 = st.columns(3)
        c1.metric("Max drift", f"{summary['max_drift']*100:.3f} %")
        c2.metric("Max base shear", f"{summary['max_base_shear']/1e3:,.1f} kN")
        c3.metric("PGA", f"{np.max(np.abs(acc_s)):.3f} m/s²")

        fig, ax = plt.subplots(2, 1, figsize=(10, 5))
        ax[0].plot(t, acc_s, color="gray")
        ax[0].set_ylabel("Ground accel [m/s²]"); ax[0].grid(True)
        ax[0].set_title("Input record")
        # Top displacement
        ax[1].plot(t, u[:, -1] * 1000, color="tab:blue")
        ax[1].set_xlabel("Time [s]"); ax[1].set_ylabel("Top disp [mm]")
        ax[1].set_title("Top-floor relative displacement")
        ax[1].grid(True)
        st.pyplot(fig); plt.close(fig)


# ============================================================
# Tab 3 - Frequency sweep (DAF, transmissibility)
# ============================================================
with tabs[3]:
    st.header("Frequency sweep")
    st.markdown("Dynamic amplification factor `H_u`, `H_a` and transmissibility "
                "`TR` as functions of frequency ratio γ = Ω/ω.")
    zetas_str = st.text_input("Damping ratios (comma-separated)", "0.02, 0.05, 0.10")
    try:
        zetas = [float(x) for x in zetas_str.split(",") if x.strip()]
    except Exception:
        zetas = [0.05]
    gamma_max = st.slider("Max γ", 1.0, 5.0, 3.0, step=0.5)

    gamma, table = FrequencySweep.sweep(zetas, gamma_range=(0, gamma_max), n=400)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for z, (Hu, Ha, TR) in table.items():
        ax[0].plot(gamma, Hu, label=f"ζ={z}")
        ax[1].plot(gamma, Ha, label=f"ζ={z}")
        ax[2].plot(gamma, TR, label=f"ζ={z}")
    for axi, title in zip(ax, ("H_u (disp.)", "H_a (accel.)", "Transmissibility")):
        axi.set_title(title); axi.grid(True); axi.legend()
        axi.set_xlabel("γ = Ω / ω")
    st.pyplot(fig); plt.close(fig)


# ============================================================
# Tab 4 - Pulses & shock spectrum
# ============================================================
with tabs[4]:
    st.header("Canonical pulses + shock spectrum")
    pulse_name = st.selectbox("Pulse shape",
                              ["half_sine", "rectangular", "triangular"])
    pulse_map = {"half_sine": Pulse.half_sine, "rectangular": Pulse.rectangular,
                 "triangular": Pulse.triangular}
    T_struct = st.number_input("Structure period T [s]", 0.05, 5.0, 1.0)
    zeta_p   = st.slider("Damping for shock spectrum", 0.0, 0.20, 0.05, key="t4_z")
    ratios = np.linspace(0.05, 3.0, 40)
    peaks = ShockSpectrum.compute(pulse_map[pulse_name], F0=1.0,
                                  t_d_values=ratios * T_struct,
                                  T_struct=T_struct, damping=zeta_p)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(ratios, peaks, "o-")
    ax.set_xlabel("t_d / T"); ax.set_ylabel("u_max · k / F₀")
    ax.set_title(f"Shock spectrum - {pulse_name}")
    ax.grid(True)
    st.pyplot(fig); plt.close(fig)
    st.caption(f"Peak amplification = **{peaks.max():.3f}** at t_d/T ≈ "
               f"{ratios[np.argmax(peaks)]:.2f}")


# ============================================================
# Tab 5 - Inelastic R-µ-T spectra
# ============================================================
with tabs[5]:
    st.header("Constant-ductility (inelastic) response spectrum")
    acc, dt, _ = load_record()
    if acc is None:
        st.warning("AcMx1985 not available.")
    else:
        mu_target = st.slider("Target ductility µ", 1.0, 8.0, 2.0, step=0.5)
        zeta_in = st.slider("Damping", 0.01, 0.10, 0.05, key="t5_z")
        periods = st.slider("Number of periods sampled", 5, 25, 12)
        T_arr = np.linspace(0.1, 3.0, periods)
        with st.spinner("Bisecting yield strength..."):
            inel = InelasticSpectrum.constant_ductility(
                acc, dt, T_arr, target_mu=mu_target, damping=zeta_in,
                tol=0.10, max_iter=20)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(T_arr, inel["R"], "o-")
        ax[0].set_xlabel("Period T [s]"); ax[0].set_ylabel("R = F_el / F_y")
        ax[0].set_title(f"Strength reduction (µ = {mu_target})"); ax[0].grid(True)
        ax[1].plot(T_arr, inel["Sa_y"] / 9.80665, "s-", color="darkorange")
        ax[1].set_xlabel("Period T [s]"); ax[1].set_ylabel("Sa_y / g")
        ax[1].set_title("Yield spectral acceleration"); ax[1].grid(True)
        st.pyplot(fig); plt.close(fig)


# ============================================================
# Tab 6 - Rayleigh / continuous beam
# ============================================================
with tabs[6]:
    st.header("Rayleigh's method + continuous Euler-Bernoulli beam")
    case = st.radio("Case",
                    ["Simply supported beam (exact)",
                     "Cantilever (exact)",
                     "Traffic signal (Rayleigh discrete)"])
    if "Simply supported" in case:
        L_b = st.number_input("Length L [m]", 1.0, 50.0, 10.0)
        EI_b = st.number_input("EI [N·m²]", 1e3, 1e10, 1e7, format="%.0f")
        rhoA = st.number_input("ρA [kg/m]", 1.0, 5000.0, 200.0)
        beam = ContinuousBeam(L=L_b, EI=EI_b, rho_A=rhoA, boundary="simply_supported")
        ws = beam.frequencies(4)
        st.table({"Mode": [1, 2, 3, 4],
                  "ω [rad/s]": [f"{w:.3f}" for w in ws],
                  "f [Hz]":    [f"{w/2/np.pi:.3f}" for w in ws]})
        x = np.linspace(0, L_b, 200)
        fig, ax = plt.subplots(figsize=(8, 4))
        for n in range(1, 4):
            ax.plot(x, beam.mode_shape(n, x), label=f"Mode {n}")
        ax.grid(True); ax.legend(); ax.set_xlabel("x [m]")
        ax.set_title("Mass-normalised mode shapes")
        st.pyplot(fig); plt.close(fig)
    elif "Cantilever" in case:
        L_b = st.number_input("Length L [m]", 1.0, 30.0, 5.0)
        EI_b = st.number_input("EI [N·m²]", 1e3, 1e10, 1e7, format="%.0f")
        rhoA = st.number_input("ρA [kg/m]", 1.0, 5000.0, 200.0)
        beam = ContinuousBeam(L=L_b, EI=EI_b, rho_A=rhoA, boundary="cantilever")
        ws = beam.frequencies(4)
        st.table({"Mode": [1, 2, 3, 4],
                  "ω [rad/s]": [f"{w:.3f}" for w in ws],
                  "f [Hz]":    [f"{w/2/np.pi:.3f}" for w in ws]})
    else:
        st.markdown("Traffic signal (Rayleigh, polynomial shape):")
        d_tube = st.number_input("Tube diameter [m]", 0.02, 0.30, 0.08)
        thk    = st.number_input("Tube thickness [mm]", 0.5, 10.0, 2.0)
        h_pole = st.number_input("Pole height [m]", 1.0, 8.0, 3.5)
        d_sign = st.number_input("Sign diameter [m]", 0.30, 1.50, 0.60)
        rho, EI = CrossSection.circular_tube(d_tube, thk/1000, 7700, 210e9)
        top_m  = CrossSection.circular_plate(d_sign, 0.001, 7700)
        psi, d2 = ShapeFunctions.cantilever_polynomial(h_pole)
        sdof = RayleighMethod.equivalent_sdof(h_pole, EI, rho, psi, d2,
                                              point_masses=[(h_pole, top_m)])
        st.metric("Natural frequency", f"{sdof.frequency_n:.2f} Hz")
        st.metric("Equivalent mass", f"{sdof.mass:.2f} kg")


# ============================================================
# Tab 7 - Moving load on beam
# ============================================================
with tabs[7]:
    st.header("Moving point load on simply-supported beam")
    L_b = st.number_input("Beam length L [m]", 1.0, 50.0, 31.4, key="t7_L")
    EI_b = st.number_input("EI [N·m²]", 1e3, 1e11, 7e7, key="t7_EI", format="%.0f")
    rhoA = st.number_input("ρA [kg/m]", 10.0, 5000.0, 1400.0, key="t7_rA")
    P_load = st.number_input("Point load P [N]", 100.0, 1e6, 1000.0, key="t7_P")
    v_load = st.number_input("Speed v [m/s]", 1.0, 50.0, 10.0, key="t7_v")
    beam = ContinuousBeam(L=L_b, EI=EI_b, rho_A=rhoA, boundary="simply_supported")
    ml = MovingLoadOnBeam(beam, P=P_load, v=v_load)
    DAF = ml.dynamic_amplification_factor(n_modes=3, damping=0.02)
    st.metric("Dynamic amplification factor (DAF)", f"{DAF:.3f}")
    # Plot u(t) at midspan
    t_end = ml.transit_time() * 1.5
    t = np.linspace(0, t_end, 300)
    u = ml.solve(t, np.array([L_b/2]), n_modes=3, damping=0.02)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, u[:, 0]*1000)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Midspan disp. [mm]")
    ax.set_title(f"Midspan response (load enters at t=0, leaves at t={ml.transit_time():.2f}s)")
    ax.grid(True)
    st.pyplot(fig); plt.close(fig)


# ============================================================
# Tab 8 - Nonlinear SDOF hysteresis
# ============================================================
with tabs[8]:
    st.header("Nonlinear SDOF — bilinear hysteresis")
    m_nl = st.number_input("Mass m [kg]", 100.0, 1e6, 1000.0, key="t8_m")
    k_nl = st.number_input("Stiffness k [N/m]", 1e3, 1e9, 1e6, key="t8_k", format="%.0f")
    fy   = st.number_input("Yield force fy [N]", 100.0, 1e7, 1e4, key="t8_fy")
    alpha = st.slider("Post-yield ratio α", 0.0, 0.30, 0.05, key="t8_a")
    zeta_nl = st.slider("Damping", 0.0, 0.20, 0.05, key="t8_z")
    F_amp = st.number_input("Cyclic force amplitude [N]", 100.0, 1e7, 3e4, key="t8_F")
    f_force = st.number_input("Force frequency [Hz]", 0.1, 10.0, 1.0, key="t8_ff")

    nl = NonlinearSDOF(mass=m_nl, stiffness=k_nl, damping_ratio=zeta_nl,
                       yield_force=fy, post_yield_ratio=alpha)
    t = np.linspace(0, 5, 2000)
    F = F_amp * np.sin(2*np.pi*f_force*t)
    u, v, fs = nl.solve_newmark_nonlinear(t, F)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(t, u*1000); ax[0].grid(True)
    ax[0].set_xlabel("Time [s]"); ax[0].set_ylabel("u [mm]")
    ax[0].set_title("Displacement history")
    ax[1].plot(u*1000, fs/1000, color="red", alpha=0.7)
    ax[1].grid(True); ax[1].set_xlabel("u [mm]"); ax[1].set_ylabel("Fs [kN]")
    ax[1].set_title("Hysteresis loop")
    st.pyplot(fig); plt.close(fig)


# ============================================================
# Tab 9 - SHM damage detection
# ============================================================
with tabs[9]:
    st.header("SHM — frequency-shift damage detection")
    st.markdown("Healthy frequencies come from the global building. "
                "Apply a stiffness loss to simulate damage and see what the "
                "detector reports.")
    loss_pct = st.slider("Inter-storey stiffness loss [%]", 0, 60, 25)
    floor_dam = st.selectbox("Damaged floor", list(range(1, n_stories+1)), index=0) - 1
    # Build damaged model: replace stiffness vector
    k_vec = np.full(n_stories, stiff)
    k_vec[floor_dam] *= (1 - loss_pct/100)
    bld_dam = BuildingGenerator.create_shear_building(
        n_stories=n_stories, mass_per_floor=mass,
        stiffness_per_floor=k_vec, damping_ratio=zeta)
    om_h = modal["omegas"]
    om_d, _ = bld_dam.perform_modal_analysis()
    det = DamageDetector(om_h / (2*np.pi), alert_threshold=0.05)
    out = det.evaluate(om_d / (2*np.pi))
    st.metric("Worst damage index", f"{out['worst_damage_index']*100:.2f} %",
              delta=("ALERT" if out["alert"] else "OK"),
              delta_color="inverse" if out["alert"] else "normal")
    st.info(out["verdict"])
    st.table(pd.DataFrame(out["per_mode"]))


# ============================================================
# Tab 10 - Cost optimiser
# ============================================================
with tabs[10]:
    st.header("Cost-based column optimiser")
    acc, dt, _ = load_record()
    if acc is None:
        st.warning("AcMx1985 not available.")
    else:
        scale_o = st.slider("Record scale", 0.1, 2.0, 0.5, key="t10_s")
        drift_lim = st.slider("Drift limit [%]", 0.5, 2.0, 1.2) / 100
        b_min = st.number_input("Min column side [m]", 0.1, 0.8, 0.25, key="t10_bmin")
        b_max = st.number_input("Max column side [m]", 0.3, 1.5, 0.80, key="t10_bmax")
        if st.button("Optimise"):
            with st.spinner("Running L-BFGS-B with penalty..."):
                opt = CostOptimizer(n_floors=n_stories,
                                    mass_per_floor=mass,
                                    story_height=3.0,
                                    E=25e9, record_accel=acc*scale_o, dt=dt,
                                    damping_ratio=zeta,
                                    drift_limit=drift_lim,
                                    n_columns_per_floor=4,
                                    b_bounds=(b_min, b_max))
                res = opt.run()
            a, b, c, d = st.columns(4)
            a.metric("b_opt", f"{res['b_opt_m']*1000:.0f} mm")
            b.metric("Cost", f"USD {res['cost_usd']:,.0f}")
            c.metric("Drift", f"{res['max_drift']*100:.3f} %")
            d.metric("T₁", f"{res['T1_s']:.3f} s")
            st.success(f"Converged in {res['iterations']} iterations")


# ============================================================
# Tab 11 - ML predictor
# ============================================================
with tabs[11]:
    st.header("ML drift predictor")
    st.markdown("Gradient-boosting regression trained on a physics-based "
                "synthetic dataset. Replaceable with real-world data via `fit()`.")
    ml_T1 = st.number_input("T₁ [s]", 0.1, 4.0, 0.7, key="t11_T")
    ml_mass = st.number_input("Total mass [kg]", 1e5, 1e7, 1e6, key="t11_M",
                              format="%.0f")
    ml_Vb  = st.number_input("Base-shear capacity [kN]", 100.0, 5e4, 2e3,
                             key="t11_V")
    ml_pga = st.slider("PGA [g]", 0.05, 0.50, 0.20, step=0.01)
    if "ml_model" not in st.session_state:
        with st.spinner("Training model..."):
            st.session_state.ml_model = DriftMLPredictor().fit()
    ml = st.session_state.ml_model
    out = ml.predict(n_stories=n_stories, T1=ml_T1, total_mass=ml_mass,
                     base_shear_capacity=ml_Vb*1000, pga=ml_pga)
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted drift", f"{out['max_drift_pred']*100:.3f} %")
    c2.metric("Category", out["category"])
    c3.metric("Exceeds 1%?",
              "YES" if out["exceeds_1pct_limit"] else "NO",
              delta_color="inverse" if out["exceeds_1pct_limit"] else "normal")

    st.subheader("Feature importance")
    fi = ml.feature_importance()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(list(fi.keys()), list(fi.values()))
    ax.set_xlabel("Relative importance"); ax.grid(True, axis="x")
    st.pyplot(fig); plt.close(fig)


# ============================================================
# Tab 12 - Audit & report generator
# ============================================================
with tabs[12]:
    st.header("Audit + automatic report generation")
    acc, dt, _ = load_record()
    if acc is None:
        st.warning("AcMx1985 not available.")
    else:
        scale_r = st.slider("Record scale", 0.1, 2.0, 1.0, key="t12_s")
        t = np.arange(len(acc)) * dt
        infl = np.ones(n_stories)
        F = (-building.mass_matrix @ np.outer(acc*scale_r, infl).T).T
        u, v, a = DirectSolver.solve_mdof_newmark(building, t, F)
        res_dyn = DynamicResults(t, u, v, a, building)

        # Technical Review with fingerprint
        review = TechnicalReview(building, res_dyn,
                                 code_params={"aa": 0.20, "av": 0.20,
                                              "fa": 1.2, "fv": 1.6})
        review.check_bad_practices()
        review.compare_against_code("NSR-10")
        fingerprint = review.get_reproducibility_fingerprint()
        st.code(review.generate_audit_text())

        # Interventoría concept
        inter = InterventoriaReviewEngine(building, res_dyn,
                                          code_params={"code_name": "NSR-10",
                                                       "uso": "I"})
        inter.verify_normative()
        inter.check_numerical_validity()
        inter.identify_structural_risks()
        st.code(inter.generate_interventoria_concept())

        # Auto report
        project = st.text_input("Project name", "Demo Building 5-storey")
        engineer = st.text_input("Engineer", f"{BRAND_NAME} User")
        if st.button("Generate report (MD + HTML + DOCX)"):
            with st.spinner("Generating..."):
                rep = ReportGenerator(project, engineer=engineer)
                rep.add_section("Scope", "Linear shear-building under "
                                "AcMx1985 record.")
                rep.add_dynamic_summary(building, res_dyn)
                rep.add_section("Audit", review.generate_audit_text())
                rep.add_section("Interventoría",
                                inter.generate_interventoria_concept())
                tmp = tempfile.mkdtemp()
                files = rep.save(os.path.join(tmp, f"{BRAND_SLUG}_report"))
            for label, path in files.items():
                with open(path, "rb") as f:
                    st.download_button(f"Download {label.upper()}",
                                       f.read(),
                                       file_name=os.path.basename(path),
                                       key=f"dl_{label}")
            st.success(f"Fingerprint: {rep.fingerprint()}")


# ============================================================
# Tab 13 - Incremental Dynamic Analysis
# ============================================================
with tabs[13]:
    st.header("Incremental Dynamic Analysis (IDA)")
    acc, dt, _ = load_record()
    if acc is None:
        st.warning("AcMx1985 not available.")
    else:
        steps_str = st.text_input("PGA steps [g] (comma-separated)",
                                  "0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5")
        steps = [float(s) for s in steps_str.split(",") if s.strip()]
        if st.button("Run IDA"):
            with st.spinner("Scaling record & running Newmark per PGA..."):
                ida = IncrementalDynamicAnalysis(building, acc, dt)
                data = ida.run(steps)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(data["drift_array"] * 100, data["pga_array"], "o-", lw=2)
            ax.axvline(1.0, color="green", linestyle="--", label="Service (1%)")
            ax.axvline(2.0, color="orange", linestyle="--", label="Damage (2%)")
            ax.set_xlabel("Max story drift [%]")
            ax.set_ylabel("PGA [g]")
            ax.set_title("Capacity curve (IDA)")
            ax.grid(True); ax.legend()
            st.pyplot(fig); plt.close(fig)
            st.dataframe(pd.DataFrame({
                "PGA [g]": data["pga_array"],
                "Max drift [%]": data["drift_array"] * 100,
            }))
