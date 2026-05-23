"""
DynamicsJm native desktop application (Tkinter + matplotlib).

Pure-Python, no browser, no server. Launch with:

    python app/desktop.py

or double-click `app/DynamicsJm.bat` on Windows.
"""
from __future__ import annotations
import os
import sys
import threading
import tempfile
import traceback
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dynamicsjm import (
    BuildingGenerator, DirectSolver, DynamicResults,
    SeismicCode, ResponseSpectrum, ModalResponseSpectrumAnalysis,
    AccelerogramLoader,
    RayleighMethod, ShapeFunctions, CrossSection,
    FrequencySweep, Pulse, ShockSpectrum, InelasticSpectrum,
    ContinuousBeam, MovingLoadOnBeam,
    NonlinearSDOF,
    DamageDetector, CostOptimizer, DriftMLPredictor,
    ReportGenerator,
    TechnicalReview, InterventoriaReviewEngine,
    IncrementalDynamicAnalysis,
    # v5.6.0 additions
    TunedMassDamper, ControlledMDOFResponse,
    ViscousDamper, FrictionPendulumIsolator,
    FragilityCurve, LossEstimator, HazardCurve,
    Rectangular, Circular, HollowCircular, HollowRectangular,
    IShape, TShape, CompositeSection,
    ETABSLink,
    # Previously hidden exports we now surface
    SDOFSystem, MDOFSystem,
    FourierSeries, HarmonicSDOFResponse, WalkingPulse,
    RitzRayleighReduction, StaticCondensation, CaugheyDamping,
    Beam2DElement, FrameAssembler,
    SignalProcessor, Visualizer, SAP2000Interop,
    AxialBar,
)
from dynamicsjm.seismology.nsr10_map import NSR10SeismicMap
import dynamicsjm
from dynamicsjm._brand import NAME as BRAND_NAME, SLUG as BRAND_SLUG

DOC_DIR = os.path.join(ROOT, "..", "Documentos de referencia 10. STRUCTURAL DYNAMICS")
DEFAULT_RECORD = os.path.join(DOC_DIR, "4. LABORATORY", "AcMx1985.txt")


# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------
def make_canvas(parent) -> tuple[Figure, FigureCanvasTkAgg]:
    fig = Figure(figsize=(7, 4.2), dpi=90)
    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    return fig, canvas


def labelled_entry(parent, label, default, row, width=12, decimals=None):
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=2)
    var = tk.StringVar(value=str(default))
    ent = ttk.Entry(parent, textvariable=var, width=width)
    ent.grid(row=row, column=1, sticky="ew", padx=4, pady=2)
    return var


def labelled_combo(parent, label, options, default, row, width=14):
    ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=2)
    var = tk.StringVar(value=default)
    cb = ttk.Combobox(parent, textvariable=var, values=options, width=width-2,
                      state="readonly")
    cb.grid(row=row, column=1, sticky="ew", padx=4, pady=2)
    return var


def to_float(s, default=0.0):
    try:
        return float(s)
    except Exception:
        return default


def to_int(s, default=0):
    try:
        return int(float(s))
    except Exception:
        return default


# ================================================================
# Main application
# ================================================================
class DynamicsApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title(f"{BRAND_NAME} v{dynamicsjm.__version__} — Desktop")
        root.geometry("1280x780")
        root.minsize(1100, 700)

        # Global building variables
        self.n_stories = tk.IntVar(value=5)
        self.mass = tk.DoubleVar(value=200_000.0)
        self.stiff = tk.DoubleVar(value=5.0e7)
        self.zeta = tk.DoubleVar(value=0.05)
        self.record_path = tk.StringVar(value=DEFAULT_RECORD if os.path.exists(DEFAULT_RECORD) else "")
        self._record_cache = None      # (acc, dt, units)
        self._last_dyn_results = None  # cached DynamicResults for export

        # --- Layout: left sidebar + notebook ---
        self._build_menu()
        self._build_sidebar()
        self._build_notebook()
        self._build_statusbar()

        # Initial refresh
        self.refresh_building()

    # ------------------------------------------------------------
    # Menu bar
    # ------------------------------------------------------------
    def _build_menu(self):
        bar = tk.Menu(self.root)
        filemenu = tk.Menu(bar, tearoff=0)
        filemenu.add_command(label="Load accelerogram...", command=self._pick_record)
        filemenu.add_separator()
        filemenu.add_command(label="Import building CSV (SAP2000/ETABS)...",
                             command=self._import_sap_csv)
        filemenu.add_command(label="Export current results to CSV...",
                             command=self._export_results_csv)
        filemenu.add_separator()
        filemenu.add_command(label="Exit", command=self.root.quit)
        bar.add_cascade(label="File", menu=filemenu)

        helpmenu = tk.Menu(bar, tearoff=0)
        helpmenu.add_command(label=f"About {BRAND_NAME}", command=self._about)
        bar.add_cascade(label="Help", menu=helpmenu)
        self.root.config(menu=bar)

    def _import_sap_csv(self):
        path = filedialog.askopenfilename(
            title="Choose SAP2000/ETABS export CSV",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if not path:
            return
        sys_ = SAP2000Interop.import_from_csv(path)
        if sys_ is None:
            messagebox.showerror("Import failed",
                                 "Could not parse CSV. Required columns: "
                                 "Story, Mass, Stiffness.")
            return
        self.building = sys_
        self.modal = sys_.compute_modal_properties()
        # Update sidebar to reflect imported n_stories (other inputs are per-floor;
        # if the imported mass/stiffness is heterogeneous we keep the diagonals)
        n = sys_.mass_matrix.shape[0]
        self.n_stories.set(n)
        self.kpi_t1.config(text=f"T1 = {self.modal['periods'][0]:.3f} s")
        self.kpi_meff.config(text=f"ΣMeff = {sum(self.modal['meff_percentage']):.1f} %")
        self.kpi_mass.config(text=f"Total mass = "
                              f"{sum(np.diag(sys_.mass_matrix))/1000:.0f} t")
        for cb in getattr(self, "_refresh_callbacks", []):
            try: cb()
            except Exception: pass
        messagebox.showinfo("Imported", f"Loaded {n}-storey building from CSV.")
        self.set_status(f"Imported {os.path.basename(path)}")

    def _export_results_csv(self):
        if not hasattr(self, "_last_dyn_results") or self._last_dyn_results is None:
            messagebox.showinfo("No results",
                                "Run a time-history analysis first (Tab 'Time-history').")
            return
        path = filedialog.asksaveasfilename(
            title="Save results CSV",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")])
        if path:
            SAP2000Interop.export_results_to_csv(self._last_dyn_results, path)
            messagebox.showinfo("Saved", f"Wrote results to:\n{path}")

    def _about(self):
        messagebox.showinfo(
            BRAND_NAME,
            f"{BRAND_NAME} Suite v{dynamicsjm.__version__}\n\n"
            "Structural dynamics + earthquake engineering toolkit.\n"
            "Native desktop UI built on Tkinter + matplotlib.\n"
            "Engine: pure-Python (numpy/scipy/pydantic).")

    # ------------------------------------------------------------
    # Sidebar (global inputs)
    # ------------------------------------------------------------
    def _build_sidebar(self):
        side = ttk.Frame(self.root, padding=8, relief=tk.RIDGE)
        side.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(side, text="GLOBAL BUILDING",
                  font=("TkDefaultFont", 10, "bold")).pack(pady=(0, 6))

        for label, var in [("Stories", self.n_stories),
                           ("Mass/floor [kg]", self.mass),
                           ("Stiffness/floor [N/m]", self.stiff),
                           ("Damping ratio", self.zeta)]:
            row = ttk.Frame(side); row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=label, width=18).pack(side=tk.LEFT)
            ttk.Entry(row, textvariable=var, width=14).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Separator(side).pack(fill=tk.X, pady=8)
        ttk.Label(side, text="ACCELEROGRAM",
                  font=("TkDefaultFont", 10, "bold")).pack(pady=(0, 4))
        ttk.Label(side, text="Path:").pack(anchor="w")
        ttk.Entry(side, textvariable=self.record_path, width=28).pack(fill=tk.X)
        ttk.Button(side, text="Browse...", command=self._pick_record).pack(fill=tk.X, pady=2)

        ttk.Separator(side).pack(fill=tk.X, pady=8)
        ttk.Button(side, text="Apply / Refresh", command=self.refresh_building).pack(fill=tk.X, pady=2)

        # KPI labels (updated by refresh_building)
        ttk.Separator(side).pack(fill=tk.X, pady=8)
        ttk.Label(side, text="KPIs", font=("TkDefaultFont", 10, "bold")).pack()
        self.kpi_t1 = ttk.Label(side, text="T1 = – s"); self.kpi_t1.pack(anchor="w")
        self.kpi_meff = ttk.Label(side, text="ΣMeff = – %"); self.kpi_meff.pack(anchor="w")
        self.kpi_mass = ttk.Label(side, text="Total mass = – t"); self.kpi_mass.pack(anchor="w")

    def _pick_record(self):
        p = filedialog.askopenfilename(
            title="Choose accelerogram file",
            filetypes=[("Text", "*.txt *.dat *.csv"), ("All", "*.*")])
        if p:
            self.record_path.set(p)
            self._record_cache = None
            self.set_status(f"Record set: {os.path.basename(p)}")

    def load_record(self):
        if self._record_cache is not None:
            return self._record_cache
        p = self.record_path.get()
        if not p or not os.path.exists(p):
            return None
        try:
            acc, dt, units = AccelerogramLoader.load_upc(p)
            self._record_cache = (acc, dt, units)
            return self._record_cache
        except Exception:
            return None

    # ------------------------------------------------------------
    # Notebook (one tab per major module)
    # ------------------------------------------------------------
    def _build_notebook(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.tabs = {}
        for name, builder in [
            ("Overview",         self._tab_overview),
            ("Modal & MRSA",     self._tab_mrsa),
            ("Time-history",     self._tab_th),
            ("Frequency sweep",  self._tab_sweep),
            ("Pulses & shock",   self._tab_pulses),
            ("Inelastic",        self._tab_inelastic),
            ("Rayleigh & beams", self._tab_rayleigh),
            ("Moving load",      self._tab_moving),
            ("Hysteresis (NL)",  self._tab_hysteresis),
            ("SHM (damage)",     self._tab_shm),
            ("Cost optimiser",   self._tab_cost),
            ("ML predictor",     self._tab_ml),
            ("Audit & report",   self._tab_report),
            ("IDA",              self._tab_ida),
            ("TMD / Control",    self._tab_tmd),
            ("PBEE / Loss",      self._tab_pbee),
            ("Sections",         self._tab_sections),
            ("Frame builder",    self._tab_frame),
            ("Signal & Fourier", self._tab_signal),
            ("MDOF tools",       self._tab_mdof_tools),
            ("Animation",        self._tab_animation),
            ("ETABS link",       self._tab_etabs),
        ]:
            frame = ttk.Frame(self.nb)
            self.nb.add(frame, text=name)
            self.tabs[name] = frame
            builder(frame)

        # --- Mejora B: tabs MVC nuevas (coexisten con las legacy) ---
        try:
            from .desktop_tabs.modal_tab import ModalTab
            from .desktop_tabs.control_tab import ControlTab
            self._mvc_modal = ModalTab(self.nb)
            self._mvc_control = ControlTab(self.nb)
        except Exception as exc:
            import logging
            logging.getLogger("dynamicsjm.desktop").warning(
                "No se pudieron cargar tabs MVC: %s", exc)

    def _build_statusbar(self):
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN,
                  anchor="w").pack(side=tk.BOTTOM, fill=tk.X)

    def set_status(self, msg):
        self.status_var.set(msg)
        self.root.update_idletasks()

    # ============================================================
    # Building & modal refresh
    # ============================================================
    def refresh_building(self):
        try:
            n = self.n_stories.get()
            m = self.mass.get()
            k = self.stiff.get()
            z = self.zeta.get()
            self.building = BuildingGenerator.create_shear_building(
                n_stories=n, mass_per_floor=m,
                stiffness_per_floor=k, damping_ratio=z)
            self.modal = self.building.compute_modal_properties()
            self.kpi_t1.config(text=f"T1 = {self.modal['periods'][0]:.3f} s")
            self.kpi_meff.config(text=f"ΣMeff = {sum(self.modal['meff_percentage']):.1f} %")
            self.kpi_mass.config(text=f"Total mass = {n*m/1000:.0f} t")
            # Refresh all tabs that depend on the building
            for cb in getattr(self, "_refresh_callbacks", []):
                try: cb()
                except Exception: pass
            self.set_status("Building refreshed.")
        except Exception as exc:
            messagebox.showerror("Error building model", str(exc))

    def _register_refresh(self, callback):
        if not hasattr(self, "_refresh_callbacks"):
            self._refresh_callbacks = []
        self._refresh_callbacks.append(callback)

    # ============================================================
    # Tab 0 – Overview
    # ============================================================
    def _tab_overview(self, frame):
        text = scrolledtext.ScrolledText(frame, wrap=tk.WORD, font=("Consolas", 10))
        text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        intro = f"""{BRAND_NAME} Suite v{dynamicsjm.__version__}
================================================

This is the native desktop UI. Every tab is wired to a different
module of the {BRAND_NAME} library. The left sidebar holds the
global building definition shared by most tabs.

Capability matrix:
  • systems    : SDOF, MDOF, NonlinearSDOF, continuous beams, axial bars
  • solvers    : Newmark-β, Wilson-θ, HHT-α, Central Diff, Duhamel
  • seismology : Sd/Sv/Sa, NSR-10, ASCE 7, Eurocode 8, R-µ-T inelastic,
                  Fourier, shock spectrum
  • methods    : Rayleigh, Ritz-Rayleigh, Static condensation (Guyan),
                  Caughey damping
  • continuum  : Exact Euler-Bernoulli beams, axial bars, moving-load solver
  • fem        : 2D beam-column + FrameAssembler with SSI springs
  • analysis   : StructuralDiagnosis, Technical Review (fingerprint),
                  Interventoría, IDA, MRSA SRSS/CQC, SHM, ML predictor
  • utils      : FFT, Butterworth, baseline correction, Cost optimizer,
                  Auto report (MD/HTML/DOCX), accelerogram loader

Usage tips
----------
* Set the global building in the sidebar, then click "Apply / Refresh".
* "File → Load accelerogram..." picks a record (UPC/PEER-like format).
* Most tabs include an "Update" button to recompute with current inputs.
* Long tasks (cost optimiser, IDA, ML) run on background threads;
  watch the status bar for progress.
"""
        text.insert("1.0", intro)
        text.configure(state="disabled")

    # ============================================================
    # Tab 1 – Modal & MRSA
    # ============================================================
    def _tab_mrsa(self, frame):
        left = ttk.Frame(frame); left.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=6)
        right = ttk.Frame(frame); right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Modal table
        ttk.Label(left, text="Modal properties",
                  font=("TkDefaultFont", 9, "bold")).pack()
        cols = ("mode", "T", "omega", "meff")
        tree = ttk.Treeview(left, columns=cols, show="headings", height=10)
        for c, txt in zip(cols, ("Mode", "T [s]", "ω [rad/s]", "Meff %")):
            tree.heading(c, text=txt); tree.column(c, width=70, anchor="center")
        tree.pack(fill=tk.X)
        self.mrsa_table = tree

        # Spectrum source
        ttk.Separator(left).pack(fill=tk.X, pady=6)
        ttk.Label(left, text="Spectrum source",
                  font=("TkDefaultFont", 9, "bold")).pack(anchor="w")
        self.mrsa_src = tk.StringVar(value="NSR-10")
        for opt in ("NSR-10", "Eurocode 8", "ASCE 7-22", "Record"):
            ttk.Radiobutton(left, text=opt, variable=self.mrsa_src, value=opt,
                            command=self._mrsa_src_changed).pack(anchor="w")

        # Spectrum-specific inputs
        self.mrsa_inputs = ttk.LabelFrame(left, text="Inputs"); self.mrsa_inputs.pack(fill=tk.X, pady=4)

        self.mrsa_city  = tk.StringVar(value="bogota")
        self.mrsa_soil  = tk.StringVar(value="D")
        self.mrsa_ag    = tk.DoubleVar(value=0.25)
        self.mrsa_sds   = tk.DoubleVar(value=0.5)
        self.mrsa_sd1   = tk.DoubleVar(value=0.3)
        self.mrsa_combo = tk.StringVar(value="SRSS")
        self._mrsa_src_changed()

        ttk.Separator(left).pack(fill=tk.X, pady=4)
        for combo in ("SRSS", "CQC"):
            ttk.Radiobutton(left, text=combo, variable=self.mrsa_combo,
                            value=combo).pack(anchor="w")
        ttk.Button(left, text="Run MRSA",
                   command=self._mrsa_run).pack(fill=tk.X, pady=8)
        self.mrsa_summary = ttk.Label(left, text="", justify="left")
        self.mrsa_summary.pack(anchor="w")

        self.mrsa_fig, self.mrsa_canvas = make_canvas(right)
        self._register_refresh(self._mrsa_refresh_table)

    def _mrsa_src_changed(self):
        for w in self.mrsa_inputs.winfo_children(): w.destroy()
        src = self.mrsa_src.get()
        if src == "NSR-10":
            ttk.Label(self.mrsa_inputs, text="City").grid(row=0, column=0, sticky="w")
            ttk.Combobox(self.mrsa_inputs, textvariable=self.mrsa_city,
                         values=NSR10SeismicMap.cities(),
                         state="readonly", width=14).grid(row=0, column=1)
            ttk.Label(self.mrsa_inputs, text="Soil").grid(row=1, column=0, sticky="w")
            ttk.Combobox(self.mrsa_inputs, textvariable=self.mrsa_soil,
                         values=["A", "B", "C", "D", "E"],
                         state="readonly", width=14).grid(row=1, column=1)
        elif src == "Eurocode 8":
            ttk.Label(self.mrsa_inputs, text="ag [g]").grid(row=0, column=0, sticky="w")
            ttk.Entry(self.mrsa_inputs, textvariable=self.mrsa_ag, width=12).grid(row=0, column=1)
            ttk.Label(self.mrsa_inputs, text="Soil").grid(row=1, column=0, sticky="w")
            ttk.Combobox(self.mrsa_inputs, textvariable=self.mrsa_soil,
                         values=["A", "B", "C", "D", "E"],
                         state="readonly", width=14).grid(row=1, column=1)
        elif src == "ASCE 7-22":
            ttk.Label(self.mrsa_inputs, text="Sds").grid(row=0, column=0, sticky="w")
            ttk.Entry(self.mrsa_inputs, textvariable=self.mrsa_sds, width=12).grid(row=0, column=1)
            ttk.Label(self.mrsa_inputs, text="Sd1").grid(row=1, column=0, sticky="w")
            ttk.Entry(self.mrsa_inputs, textvariable=self.mrsa_sd1, width=12).grid(row=1, column=1)
        else:
            ttk.Label(self.mrsa_inputs, text="Uses sidebar accelerogram").pack()

    def _mrsa_refresh_table(self):
        if not hasattr(self, "mrsa_table"): return
        for row in self.mrsa_table.get_children(): self.mrsa_table.delete(row)
        for i, (T, w, m) in enumerate(zip(self.modal["periods"],
                                          self.modal["omegas"],
                                          self.modal["meff_percentage"])):
            self.mrsa_table.insert("", "end", values=(
                i + 1, f"{T:.3f}", f"{w:.3f}", f"{m:.1f}"))

    def _mrsa_run(self):
        try:
            src = self.mrsa_src.get()
            if src == "NSR-10":
                params = NSR10SeismicMap.lookup(self.mrsa_city.get(),
                                                soil=self.mrsa_soil.get())
                p, sa = SeismicCode.nsr10_spectrum(
                    aa=params["aa"], av=params["av"],
                    fa=params["fa"], fv=params["fv"])
                sa_fn = lambda T: float(np.interp(T, p, sa)) * 9.80665
            elif src == "Eurocode 8":
                p, sa = SeismicCode.ec8_elastic_spectrum(
                    ag=self.mrsa_ag.get(), soil=self.mrsa_soil.get())
                sa_fn = lambda T: float(np.interp(T, p, sa)) * 9.80665
            elif src == "ASCE 7-22":
                p, sa = SeismicCode.asce7_spectrum(
                    sds=self.mrsa_sds.get(), sd1=self.mrsa_sd1.get())
                sa_fn = lambda T: float(np.interp(T, p, sa)) * 9.80665
            else:
                rec = self.load_record()
                if rec is None: raise RuntimeError("No accelerogram loaded.")
                acc, dt, _ = rec
                periods = np.linspace(0.05, 4.0, 30)
                Sd, Sv, Sa = ResponseSpectrum.compute_spectra(
                    acc, dt, periods, damping=self.zeta.get())
                p, sa = periods, Sa / 9.80665
                sa_fn = lambda T: float(np.interp(T, periods, Sa))

            heights = np.arange(1, self.n_stories.get() + 1) * 3.0
            mrsa = ModalResponseSpectrumAnalysis(
                self.building, sa_fn, damping=self.zeta.get(),
                storey_heights=heights)
            res = mrsa.run(self.mrsa_combo.get())

            self.mrsa_summary.config(text=(
                f"Base shear = {res['base_shear']/1e3:.1f} kN\n"
                f"Top disp = {res['u_comb'][-1]*1000:.2f} mm\n"
                f"OT moment = {res['overturning_moment']/1e3:.1f} kN·m\n"
                f"Cum. meff = {res['cumulative_meff_pct']:.1f} %"))

            self.mrsa_fig.clf()
            ax1 = self.mrsa_fig.add_subplot(1, 2, 1)
            ax1.plot(p, sa); ax1.set_xlabel("T [s]"); ax1.set_ylabel("Sa/g")
            ax1.set_title(src); ax1.grid(True)
            ax2 = self.mrsa_fig.add_subplot(1, 2, 2)
            floors = np.arange(1, self.n_stories.get() + 1)
            ax2.plot(res["u_comb"]*1000, floors, "o-", label="disp [mm]")
            ax2.plot(res["V_comb"]/1e3, floors, "s-", color="orange", label="V [kN]")
            ax2.legend(); ax2.set_ylabel("Floor")
            ax2.set_title(f"Combined ({self.mrsa_combo.get()})")
            ax2.grid(True)
            self.mrsa_fig.tight_layout()
            self.mrsa_canvas.draw()
            self.set_status("MRSA done.")
        except Exception as exc:
            messagebox.showerror("MRSA error", str(exc))

    # ============================================================
    # Tab 2 – Time-history
    # ============================================================
    def _tab_th(self, frame):
        left = ttk.Frame(frame); left.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=6)
        right = ttk.Frame(frame); right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.th_scale = tk.DoubleVar(value=1.0)
        ttk.Label(left, text="Record amplitude scale").grid(row=0, column=0, sticky="w")
        ttk.Entry(left, textvariable=self.th_scale, width=10).grid(row=0, column=1)
        ttk.Button(left, text="Run Newmark",
                   command=self._th_run).grid(row=1, column=0, columnspan=2, pady=8, sticky="ew")
        self.th_summary = ttk.Label(left, text="", justify="left")
        self.th_summary.grid(row=2, column=0, columnspan=2, sticky="w")
        self.th_fig, self.th_canvas = make_canvas(right)

    def _th_run(self):
        rec = self.load_record()
        if rec is None:
            messagebox.showerror("No record", "Load an accelerogram first.")
            return
        acc, dt, units = rec
        acc_s = acc * self.th_scale.get()
        t = np.arange(len(acc_s)) * dt
        infl = np.ones(self.n_stories.get())
        F = (-self.building.mass_matrix @ np.outer(acc_s, infl).T).T
        u, v, a = DirectSolver.solve_mdof_newmark(self.building, t, F)
        res = DynamicResults(t, u, v, a, self.building)
        self._last_dyn_results = res
        summ = res.get_max_summary()
        self.th_summary.config(text=(
            f"Units: {units}\n"
            f"PGA = {np.max(np.abs(acc_s)):.3f} m/s²\n"
            f"Max drift = {summ['max_drift']*100:.3f} %\n"
            f"Max base shear = {summ['max_base_shear']/1e3:.1f} kN\n"
            f"Max top disp = {np.max(np.abs(u[:, -1]))*1000:.2f} mm"))

        self.th_fig.clf()
        ax1 = self.th_fig.add_subplot(2, 1, 1)
        ax1.plot(t, acc_s, color="gray"); ax1.grid(True)
        ax1.set_ylabel("ag [m/s²]"); ax1.set_title("Input record")
        ax2 = self.th_fig.add_subplot(2, 1, 2)
        ax2.plot(t, u[:, -1] * 1000, color="tab:blue")
        ax2.grid(True); ax2.set_xlabel("Time [s]"); ax2.set_ylabel("u_top [mm]")
        ax2.set_title("Top-floor displacement")
        self.th_fig.tight_layout()
        self.th_canvas.draw()

    # ============================================================
    # Tab 3 – Frequency sweep
    # ============================================================
    def _tab_sweep(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.sw_z = tk.StringVar(value="0.02, 0.05, 0.10")
        self.sw_g = tk.DoubleVar(value=3.0)
        ttk.Label(top, text="ζ values (comma)").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.sw_z, width=20).pack(side=tk.LEFT, padx=4)
        ttk.Label(top, text="γ max").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.sw_g, width=6).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Plot", command=self._sw_run).pack(side=tk.LEFT, padx=8)
        self.sw_fig, self.sw_canvas = make_canvas(frame)
        self._sw_run()

    def _sw_run(self):
        try:
            zetas = [float(x) for x in self.sw_z.get().split(",") if x.strip()]
        except Exception:
            zetas = [0.05]
        gmax = self.sw_g.get()
        gamma, table = FrequencySweep.sweep(zetas, gamma_range=(0, gmax), n=500)
        self.sw_fig.clf()
        axs = self.sw_fig.subplots(1, 3)
        for z, (Hu, Ha, TR) in table.items():
            axs[0].plot(gamma, Hu, label=f"ζ={z}")
            axs[1].plot(gamma, Ha, label=f"ζ={z}")
            axs[2].plot(gamma, TR, label=f"ζ={z}")
        for ax, title in zip(axs, ("H_u", "H_a", "Transmissibility")):
            ax.set_title(title); ax.grid(True); ax.legend()
            ax.set_xlabel("γ = Ω/ω")
        self.sw_fig.tight_layout(); self.sw_canvas.draw()

    # ============================================================
    # Tab 4 – Pulses & shock spectrum
    # ============================================================
    def _tab_pulses(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.p_shape = tk.StringVar(value="half_sine")
        self.p_T = tk.DoubleVar(value=1.0)
        self.p_z = tk.DoubleVar(value=0.05)
        ttk.Label(top, text="Shape").pack(side=tk.LEFT)
        ttk.Combobox(top, textvariable=self.p_shape,
                     values=["half_sine", "rectangular", "triangular"],
                     state="readonly", width=12).pack(side=tk.LEFT, padx=4)
        ttk.Label(top, text="T struct [s]").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.p_T, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Label(top, text="ζ").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.p_z, width=6).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Compute", command=self._p_run).pack(side=tk.LEFT, padx=8)
        self.p_fig, self.p_canvas = make_canvas(frame)
        self.p_label = ttk.Label(frame, text=""); self.p_label.pack(pady=4)
        self._p_run()

    def _p_run(self):
        try:
            pulse_fn = {"half_sine": Pulse.half_sine,
                        "rectangular": Pulse.rectangular,
                        "triangular": Pulse.triangular}[self.p_shape.get()]
            ratios = np.linspace(0.05, 3.0, 40)
            peaks = ShockSpectrum.compute(pulse_fn, F0=1.0,
                                          t_d_values=ratios*self.p_T.get(),
                                          T_struct=self.p_T.get(),
                                          damping=self.p_z.get())
            self.p_fig.clf()
            ax = self.p_fig.add_subplot(111)
            ax.plot(ratios, peaks, "o-")
            ax.set_xlabel("t_d / T"); ax.set_ylabel("u_max · k / F₀")
            ax.set_title(f"Shock spectrum — {self.p_shape.get()}")
            ax.grid(True)
            self.p_fig.tight_layout(); self.p_canvas.draw()
            self.p_label.config(text=f"Peak amplification = {peaks.max():.3f}  "
                                     f"at t_d/T = {ratios[np.argmax(peaks)]:.2f}")
        except Exception as exc:
            messagebox.showerror("Pulses error", str(exc))

    # ============================================================
    # Tab 5 – Inelastic R-µ-T
    # ============================================================
    def _tab_inelastic(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.in_mu = tk.DoubleVar(value=2.0)
        self.in_z = tk.DoubleVar(value=0.05)
        ttk.Label(top, text="Target ductility µ").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.in_mu, width=6).pack(side=tk.LEFT, padx=4)
        ttk.Label(top, text="ζ").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.in_z, width=6).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Run", command=self._in_run).pack(side=tk.LEFT, padx=8)
        self.in_fig, self.in_canvas = make_canvas(frame)

    def _in_run(self):
        rec = self.load_record()
        if rec is None:
            messagebox.showerror("No record", "Load an accelerogram first."); return
        acc, dt, _ = rec
        T_arr = np.linspace(0.1, 3.0, 12)
        self.set_status("Bisecting yield strength..."); self.root.update_idletasks()
        inel = InelasticSpectrum.constant_ductility(
            acc, dt, T_arr,
            target_mu=self.in_mu.get(), damping=self.in_z.get(),
            tol=0.10, max_iter=20)
        self.in_fig.clf()
        ax1 = self.in_fig.add_subplot(1, 2, 1)
        ax1.plot(T_arr, inel["R"], "o-")
        ax1.set_xlabel("T [s]"); ax1.set_ylabel("R = F_el / F_y"); ax1.grid(True)
        ax1.set_title(f"R (µ = {self.in_mu.get()})")
        ax2 = self.in_fig.add_subplot(1, 2, 2)
        ax2.plot(T_arr, inel["Sa_y"]/9.80665, "s-", color="darkorange")
        ax2.set_xlabel("T [s]"); ax2.set_ylabel("Sa_y / g"); ax2.grid(True)
        ax2.set_title("Yield spectral accel")
        self.in_fig.tight_layout(); self.in_canvas.draw()
        self.set_status("Inelastic spectrum done.")

    # ============================================================
    # Tab 6 – Rayleigh & continuous beams
    # ============================================================
    def _tab_rayleigh(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.r_case = tk.StringVar(value="Simply supported")
        ttk.Label(top, text="Case").pack(side=tk.LEFT)
        ttk.Combobox(top, textvariable=self.r_case,
                     values=["Simply supported", "Cantilever",
                             "Traffic signal"],
                     state="readonly", width=18).pack(side=tk.LEFT, padx=4)

        self.r_inputs = ttk.LabelFrame(frame, text="Inputs")
        self.r_inputs.pack(fill=tk.X, padx=6, pady=4)
        ttk.Button(frame, text="Compute",
                   command=self._r_run).pack(pady=4)
        self.r_label = ttk.Label(frame, text=""); self.r_label.pack()
        self.r_fig, self.r_canvas = make_canvas(frame)
        self.r_case.trace_add("write", lambda *a: self._r_inputs())
        self._r_inputs()

    def _r_inputs(self):
        for w in self.r_inputs.winfo_children(): w.destroy()
        case = self.r_case.get()
        self.r_L = tk.DoubleVar(value=10.0)
        self.r_EI = tk.DoubleVar(value=1e7)
        self.r_rhoA = tk.DoubleVar(value=200.0)
        # signal-specific
        self.r_d = tk.DoubleVar(value=0.08)
        self.r_thk = tk.DoubleVar(value=2.0)
        self.r_h = tk.DoubleVar(value=3.5)
        self.r_dsign = tk.DoubleVar(value=0.60)
        if case in ("Simply supported", "Cantilever"):
            for r, (label, var) in enumerate([("L [m]", self.r_L),
                                              ("EI [N·m²]", self.r_EI),
                                              ("ρA [kg/m]", self.r_rhoA)]):
                ttk.Label(self.r_inputs, text=label).grid(row=r, column=0, sticky="w")
                ttk.Entry(self.r_inputs, textvariable=var, width=14).grid(row=r, column=1)
        else:
            for r, (label, var) in enumerate([("Tube Ø [m]", self.r_d),
                                              ("Wall thk [mm]", self.r_thk),
                                              ("Pole h [m]", self.r_h),
                                              ("Sign Ø [m]", self.r_dsign)]):
                ttk.Label(self.r_inputs, text=label).grid(row=r, column=0, sticky="w")
                ttk.Entry(self.r_inputs, textvariable=var, width=14).grid(row=r, column=1)

    def _r_run(self):
        case = self.r_case.get()
        try:
            if case == "Simply supported":
                b = ContinuousBeam(L=self.r_L.get(), EI=self.r_EI.get(),
                                   rho_A=self.r_rhoA.get(),
                                   boundary="simply_supported")
                ws = b.frequencies(4)
                self.r_label.config(text="ω [rad/s]: " +
                    "  ".join(f"{w:.3f}" for w in ws))
                self.r_fig.clf()
                ax = self.r_fig.add_subplot(111)
                x = np.linspace(0, self.r_L.get(), 200)
                for n in range(1, 4):
                    ax.plot(x, b.mode_shape(n, x), label=f"Mode {n}")
                ax.legend(); ax.grid(True); ax.set_xlabel("x [m]")
                ax.set_title("Mass-normalised mode shapes")
            elif case == "Cantilever":
                b = ContinuousBeam(L=self.r_L.get(), EI=self.r_EI.get(),
                                   rho_A=self.r_rhoA.get(),
                                   boundary="cantilever")
                ws = b.frequencies(4)
                self.r_label.config(text="ω [rad/s]: " +
                    "  ".join(f"{w:.3f}" for w in ws))
                self.r_fig.clf()
                ax = self.r_fig.add_subplot(111)
                x = np.linspace(0, self.r_L.get(), 200)
                for n in range(1, 4):
                    ax.plot(x, b.mode_shape(n, x), label=f"Mode {n}")
                ax.legend(); ax.grid(True); ax.set_xlabel("x [m]")
                ax.set_title("Cantilever mode shapes")
            else:
                rho, EI = CrossSection.circular_tube(
                    self.r_d.get(), self.r_thk.get()/1000, 7700, 210e9)
                top_m = CrossSection.circular_plate(
                    self.r_dsign.get(), 0.001, 7700)
                psi, d2 = ShapeFunctions.cantilever_polynomial(self.r_h.get())
                sdof = RayleighMethod.equivalent_sdof(
                    self.r_h.get(), EI, rho, psi, d2,
                    point_masses=[(self.r_h.get(), top_m)])
                self.r_label.config(
                    text=f"f = {sdof.frequency_n:.2f} Hz, "
                         f"m_eq = {sdof.mass:.2f} kg, "
                         f"k_eq = {sdof.stiffness:.2f} N/m")
                self.r_fig.clf()
                ax = self.r_fig.add_subplot(111)
                z = np.linspace(0, self.r_h.get(), 100)
                ax.plot([0, 0], [0, self.r_h.get()], 'k-', lw=4)
                ax.plot(psi(z)*0.5, z, color="tab:blue", lw=3, label="shape ψ(z)")
                ax.scatter([psi(self.r_h.get())*0.5],
                           [self.r_h.get()], s=200, color="red", label="sign mass")
                ax.set_aspect("equal", adjustable="datalim")
                ax.grid(True); ax.legend()
                ax.set_title("Traffic signal idealisation")
            self.r_fig.tight_layout(); self.r_canvas.draw()
        except Exception as exc:
            messagebox.showerror("Rayleigh error", str(exc))

    # ============================================================
    # Tab 7 – Moving load
    # ============================================================
    def _tab_moving(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.m_L = tk.DoubleVar(value=31.4)
        self.m_EI = tk.DoubleVar(value=7e7)
        self.m_rA = tk.DoubleVar(value=1400.0)
        self.m_P = tk.DoubleVar(value=1000.0)
        self.m_v = tk.DoubleVar(value=10.0)
        for r, (label, var) in enumerate([("L [m]", self.m_L),
                                          ("EI [N·m²]", self.m_EI),
                                          ("ρA [kg/m]", self.m_rA),
                                          ("P [N]", self.m_P),
                                          ("v [m/s]", self.m_v)]):
            ttk.Label(top, text=label).grid(row=0, column=2*r, sticky="w", padx=2)
            ttk.Entry(top, textvariable=var, width=8).grid(row=0, column=2*r+1, padx=2)
        ttk.Button(frame, text="Compute",
                   command=self._m_run).pack(pady=4)
        self.m_label = ttk.Label(frame, text=""); self.m_label.pack()
        self.m_fig, self.m_canvas = make_canvas(frame)

    def _m_run(self):
        try:
            beam = ContinuousBeam(L=self.m_L.get(), EI=self.m_EI.get(),
                                  rho_A=self.m_rA.get(),
                                  boundary="simply_supported")
            ml = MovingLoadOnBeam(beam, P=self.m_P.get(), v=self.m_v.get())
            DAF = ml.dynamic_amplification_factor(n_modes=3, damping=0.02)
            t_end = ml.transit_time() * 1.5
            t = np.linspace(0, t_end, 300)
            u = ml.solve(t, np.array([self.m_L.get()/2]),
                         n_modes=3, damping=0.02)
            self.m_label.config(text=f"DAF = {DAF:.3f}")
            self.m_fig.clf()
            ax = self.m_fig.add_subplot(111)
            ax.plot(t, u[:, 0]*1000)
            ax.set_xlabel("Time [s]"); ax.set_ylabel("Midspan disp [mm]")
            ax.set_title("Midspan response")
            ax.grid(True)
            self.m_fig.tight_layout(); self.m_canvas.draw()
        except Exception as exc:
            messagebox.showerror("Moving load error", str(exc))

    # ============================================================
    # Tab 8 – Hysteresis
    # ============================================================
    def _tab_hysteresis(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.h_m = tk.DoubleVar(value=1000.0)
        self.h_k = tk.DoubleVar(value=1e6)
        self.h_fy = tk.DoubleVar(value=1e4)
        self.h_a = tk.DoubleVar(value=0.05)
        self.h_z = tk.DoubleVar(value=0.05)
        self.h_F = tk.DoubleVar(value=3e4)
        self.h_f = tk.DoubleVar(value=1.0)
        for r, (label, var) in enumerate([("m", self.h_m), ("k", self.h_k),
                                          ("fy", self.h_fy), ("α", self.h_a),
                                          ("ζ", self.h_z), ("F0", self.h_F),
                                          ("f [Hz]", self.h_f)]):
            ttk.Label(top, text=label).grid(row=0, column=2*r, sticky="w")
            ttk.Entry(top, textvariable=var, width=8).grid(row=0, column=2*r+1)
        ttk.Button(frame, text="Solve",
                   command=self._h_run).pack(pady=4)
        self.h_fig, self.h_canvas = make_canvas(frame)

    def _h_run(self):
        try:
            nl = NonlinearSDOF(mass=self.h_m.get(), stiffness=self.h_k.get(),
                               damping_ratio=self.h_z.get(),
                               yield_force=self.h_fy.get(),
                               post_yield_ratio=self.h_a.get())
            t = np.linspace(0, 5, 2000)
            F = self.h_F.get() * np.sin(2*np.pi*self.h_f.get()*t)
            u, v, fs = nl.solve_newmark_nonlinear(t, F)
            self.h_fig.clf()
            ax1 = self.h_fig.add_subplot(1, 2, 1)
            ax1.plot(t, u*1000); ax1.grid(True)
            ax1.set_xlabel("Time [s]"); ax1.set_ylabel("u [mm]")
            ax2 = self.h_fig.add_subplot(1, 2, 2)
            ax2.plot(u*1000, fs/1000, color="red", alpha=0.7)
            ax2.grid(True); ax2.set_xlabel("u [mm]"); ax2.set_ylabel("Fs [kN]")
            self.h_fig.tight_layout(); self.h_canvas.draw()
        except Exception as exc:
            messagebox.showerror("Hysteresis error", str(exc))

    # ============================================================
    # Tab 9 – SHM
    # ============================================================
    def _tab_shm(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.sh_loss = tk.DoubleVar(value=25.0)
        self.sh_floor = tk.IntVar(value=1)
        ttk.Label(top, text="Stiffness loss [%]").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.sh_loss, width=6).pack(side=tk.LEFT, padx=4)
        ttk.Label(top, text="Damaged floor").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.sh_floor, width=6).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Detect", command=self._sh_run).pack(side=tk.LEFT, padx=8)
        self.sh_label = ttk.Label(frame, text=""); self.sh_label.pack()
        cols = ("mode", "f_san", "f_meas", "D", "severity")
        self.sh_tree = ttk.Treeview(frame, columns=cols, show="headings", height=8)
        for c, txt in zip(cols, ("Mode", "f_healthy [Hz]", "f_measured [Hz]",
                                  "D [%]", "severity")):
            self.sh_tree.heading(c, text=txt); self.sh_tree.column(c, width=120, anchor="center")
        self.sh_tree.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _sh_run(self):
        try:
            n = self.n_stories.get()
            k_vec = np.full(n, self.stiff.get())
            f = self.sh_floor.get() - 1
            if 0 <= f < n:
                k_vec[f] *= (1 - self.sh_loss.get()/100)
            bld_dam = BuildingGenerator.create_shear_building(
                n_stories=n, mass_per_floor=self.mass.get(),
                stiffness_per_floor=k_vec, damping_ratio=self.zeta.get())
            om_h = self.modal["omegas"]
            om_d, _ = bld_dam.perform_modal_analysis()
            det = DamageDetector(om_h/(2*np.pi), alert_threshold=0.05)
            out = det.evaluate(om_d/(2*np.pi))
            self.sh_label.config(text=f"Worst damage index = "
                f"{out['worst_damage_index']*100:.2f} %  →  {out['verdict']}")
            for row in self.sh_tree.get_children(): self.sh_tree.delete(row)
            for it in out["per_mode"]:
                self.sh_tree.insert("", "end", values=(
                    it["mode_id"], f"{it['f_healthy_hz']:.3f}",
                    f"{it['f_measured_hz']:.3f}",
                    f"{it['damage_index']*100:.2f}", it["severity"]))
        except Exception as exc:
            messagebox.showerror("SHM error", str(exc))

    # ============================================================
    # Tab 10 – Cost optimiser
    # ============================================================
    def _tab_cost(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.c_scale = tk.DoubleVar(value=0.5)
        self.c_drift = tk.DoubleVar(value=1.2)
        self.c_bmin = tk.DoubleVar(value=0.25)
        self.c_bmax = tk.DoubleVar(value=0.80)
        for r, (label, var) in enumerate([("Record scale", self.c_scale),
                                          ("Drift limit [%]", self.c_drift),
                                          ("b min [m]", self.c_bmin),
                                          ("b max [m]", self.c_bmax)]):
            ttk.Label(top, text=label).grid(row=0, column=2*r, sticky="w")
            ttk.Entry(top, textvariable=var, width=8).grid(row=0, column=2*r+1)
        self.c_btn = ttk.Button(frame, text="Optimise",
                                command=self._c_run_thread)
        self.c_btn.pack(pady=4)
        self.c_progress = ttk.Progressbar(frame, mode="indeterminate")
        self.c_progress.pack(fill=tk.X, padx=8)
        self.c_label = ttk.Label(frame, text="", justify="left",
                                 font=("Consolas", 10))
        self.c_label.pack(pady=8)

    def _c_run_thread(self):
        rec = self.load_record()
        if rec is None:
            messagebox.showerror("No record", "Load an accelerogram first."); return
        self.c_btn.config(state="disabled")
        self.c_progress.start(80)
        self.set_status("Cost optimiser running...")
        t = threading.Thread(target=self._c_worker, args=(rec,), daemon=True)
        t.start()

    def _c_worker(self, rec):
        try:
            acc, dt, _ = rec
            opt = CostOptimizer(
                n_floors=self.n_stories.get(),
                mass_per_floor=self.mass.get(),
                story_height=3.0, E=25e9,
                record_accel=acc*self.c_scale.get(), dt=dt,
                damping_ratio=self.zeta.get(),
                drift_limit=self.c_drift.get()/100,
                n_columns_per_floor=4,
                b_bounds=(self.c_bmin.get(), self.c_bmax.get()))
            res = opt.run()
            self.root.after(0, self._c_done, res)
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("Optimiser", str(exc)))
        finally:
            self.root.after(0, self.c_progress.stop)
            self.root.after(0, lambda: self.c_btn.config(state="normal"))

    def _c_done(self, res):
        self.c_label.config(text=(
            f"b_opt    = {res['b_opt_m']*1000:.0f} mm\n"
            f"cost     = USD {res['cost_usd']:,.0f}\n"
            f"drift    = {res['max_drift']*100:.3f} %\n"
            f"T1       = {res['T1_s']:.3f} s\n"
            f"converged: {res['converged']} ({res['iterations']} iter)"))
        self.set_status("Cost optimiser done.")

    # ============================================================
    # Tab 11 – ML predictor
    # ============================================================
    def _tab_ml(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.ml_T1 = tk.DoubleVar(value=0.7)
        self.ml_mass = tk.DoubleVar(value=1e6)
        self.ml_Vb = tk.DoubleVar(value=2000.0)
        self.ml_pga = tk.DoubleVar(value=0.20)
        for r, (label, var) in enumerate([("T1 [s]", self.ml_T1),
                                          ("total mass [kg]", self.ml_mass),
                                          ("Vb capacity [kN]", self.ml_Vb),
                                          ("PGA [g]", self.ml_pga)]):
            ttk.Label(top, text=label).grid(row=0, column=2*r, sticky="w")
            ttk.Entry(top, textvariable=var, width=10).grid(row=0, column=2*r+1)
        ttk.Button(frame, text="Predict", command=self._ml_run).pack(pady=4)
        self.ml_label = ttk.Label(frame, text="", justify="left",
                                  font=("Consolas", 10))
        self.ml_label.pack(pady=4)
        self.ml_fig, self.ml_canvas = make_canvas(frame)
        self._ml_model = None

    def _ml_run(self):
        try:
            if self._ml_model is None:
                self.set_status("Training ML model...")
                self._ml_model = DriftMLPredictor().fit()
                self.set_status("ML model trained.")
            out = self._ml_model.predict(
                n_stories=self.n_stories.get(),
                T1=self.ml_T1.get(),
                total_mass=self.ml_mass.get(),
                base_shear_capacity=self.ml_Vb.get()*1000,
                pga=self.ml_pga.get())
            self.ml_label.config(text=(
                f"predicted drift  : {out['max_drift_pred']*100:.3f} %\n"
                f"category         : {out['category']}\n"
                f"exceeds 1% limit : {out['exceeds_1pct_limit']}"))
            fi = self._ml_model.feature_importance()
            self.ml_fig.clf()
            ax = self.ml_fig.add_subplot(111)
            ax.barh(list(fi.keys()), list(fi.values()))
            ax.set_xlabel("Relative importance"); ax.grid(True, axis="x")
            ax.set_title("Feature importance")
            self.ml_fig.tight_layout(); self.ml_canvas.draw()
        except Exception as exc:
            messagebox.showerror("ML predictor", str(exc))

    # ============================================================
    # Tab 12 – Report
    # ============================================================
    def _tab_report(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.rp_proj = tk.StringVar(value="Demo Building 5-story")
        self.rp_eng  = tk.StringVar(value=f"{BRAND_NAME} User")
        ttk.Label(top, text="Project").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.rp_proj, width=30).grid(row=0, column=1, padx=4)
        ttk.Label(top, text="Engineer").grid(row=0, column=2, sticky="w")
        ttk.Entry(top, textvariable=self.rp_eng, width=24).grid(row=0, column=3, padx=4)

        ttk.Button(frame, text="Generate report",
                   command=self._rp_run).pack(pady=6)

        self.rp_text = scrolledtext.ScrolledText(frame, wrap=tk.WORD,
                                                  font=("Consolas", 9))
        self.rp_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _rp_run(self):
        rec = self.load_record()
        if rec is None:
            messagebox.showerror("No record", "Load an accelerogram first."); return
        try:
            acc, dt, _ = rec
            t = np.arange(len(acc))*dt
            n = self.n_stories.get()
            F = (-self.building.mass_matrix @ np.outer(acc, np.ones(n)).T).T
            u, v, a = DirectSolver.solve_mdof_newmark(self.building, t, F)
            res_dyn = DynamicResults(t, u, v, a, self.building)

            review = TechnicalReview(self.building, res_dyn,
                                     code_params={"aa": 0.20, "av": 0.20,
                                                  "fa": 1.2, "fv": 1.6})
            review.check_bad_practices()
            review.compare_against_code("NSR-10")
            inter = InterventoriaReviewEngine(self.building, res_dyn,
                                              code_params={"code_name": "NSR-10",
                                                            "uso": "I"})
            inter.verify_normative()
            inter.check_numerical_validity()
            inter.identify_structural_risks()

            rep = ReportGenerator(self.rp_proj.get(), engineer=self.rp_eng.get())
            rep.add_section("Scope",
                            "Linear shear-building under loaded accelerogram.")
            rep.add_dynamic_summary(self.building, res_dyn)
            rep.add_section("Technical Review",
                            review.generate_audit_text())
            rep.add_section("Interventoría",
                            inter.generate_interventoria_concept())
            tmp = tempfile.mkdtemp()
            files = rep.save(os.path.join(tmp, f"{BRAND_SLUG}_report"))

            self.rp_text.delete("1.0", tk.END)
            self.rp_text.insert(tk.END, f"Files written:\n")
            for label, path in files.items():
                self.rp_text.insert(tk.END, f"  {label.upper():>10} → {path}\n")
            self.rp_text.insert(tk.END, "\n" + "-"*60 + "\n")
            self.rp_text.insert(tk.END, rep.to_markdown())

            if messagebox.askyesno("Save report",
                                    "Save the report files to a chosen folder?"):
                dest = filedialog.askdirectory(title="Save report to...")
                if dest:
                    import shutil
                    for path in files.values():
                        shutil.copy(path, dest)
                    messagebox.showinfo("Saved", f"Report files copied to:\n{dest}")
        except Exception as exc:
            messagebox.showerror("Report error", str(exc) + "\n" + traceback.format_exc())

    # ============================================================
    # Tab 13 – IDA
    # ============================================================
    def _tab_ida(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.ida_steps = tk.StringVar(value="0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5")
        ttk.Label(top, text="PGA steps [g] (comma)").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.ida_steps, width=40).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Run IDA",
                   command=self._ida_thread).pack(side=tk.LEFT, padx=8)
        self.ida_progress = ttk.Progressbar(frame, mode="indeterminate")
        self.ida_progress.pack(fill=tk.X, padx=8)
        self.ida_fig, self.ida_canvas = make_canvas(frame)

    def _ida_thread(self):
        rec = self.load_record()
        if rec is None:
            messagebox.showerror("No record", "Load an accelerogram first."); return
        try:
            steps = [float(x) for x in self.ida_steps.get().split(",") if x.strip()]
        except Exception:
            messagebox.showerror("Bad steps", "Use comma-separated numbers."); return
        self.ida_progress.start(80)
        self.set_status("Running IDA...")
        threading.Thread(target=self._ida_worker, args=(rec, steps),
                         daemon=True).start()

    def _ida_worker(self, rec, steps):
        try:
            acc, dt, _ = rec
            ida = IncrementalDynamicAnalysis(self.building, acc, dt)
            data = ida.run(steps)
            self.root.after(0, self._ida_done, data)
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("IDA", str(exc)))
        finally:
            self.root.after(0, self.ida_progress.stop)
            self.root.after(0, lambda: self.set_status("IDA done."))

    def _ida_done(self, data):
        self.ida_fig.clf()
        ax = self.ida_fig.add_subplot(111)
        ax.plot(data["drift_array"]*100, data["pga_array"], "o-", lw=2)
        ax.axvline(1.0, color="green", linestyle="--", label="Service (1%)")
        ax.axvline(2.0, color="orange", linestyle="--", label="Damage (2%)")
        ax.set_xlabel("Max story drift [%]"); ax.set_ylabel("PGA [g]")
        ax.set_title("Capacity curve (IDA)")
        ax.grid(True); ax.legend()
        self.ida_fig.tight_layout(); self.ida_canvas.draw()


    # ============================================================
    # Tab 14 – TMD / Control (TMD + Viscous + FPS isolator)
    # ============================================================
    def _tab_tmd(self, frame):
        snb = ttk.Notebook(frame); snb.pack(fill=tk.BOTH, expand=True)
        # --- TMD ---
        a = ttk.Frame(snb); snb.add(a, text="Tuned Mass Damper")
        top = ttk.Frame(a); top.pack(fill=tk.X, padx=6, pady=6)
        self.tmd_mu = tk.DoubleVar(value=0.02)
        self.tmd_node = tk.IntVar(value=0)
        ttk.Label(top, text="Mass ratio µ").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.tmd_mu, width=10).grid(row=0, column=1)
        ttk.Label(top, text="Attach to floor (1=top)").grid(row=0, column=2, sticky="w")
        ttk.Entry(top, textvariable=self.tmd_node, width=6).grid(row=0, column=3)
        ttk.Button(top, text="Compute & compare",
                   command=self._tmd_run).grid(row=0, column=4, padx=8)
        self.tmd_label = ttk.Label(a, text="", justify="left",
                                    font=("Consolas", 10))
        self.tmd_label.pack(pady=4)
        self.tmd_fig, self.tmd_canvas = make_canvas(a)

        # --- Viscous damper sizing ---
        b = ttk.Frame(snb); snb.add(b, text="Viscous damper")
        topB = ttk.Frame(b); topB.pack(fill=tk.X, padx=6, pady=6)
        self.vd_mode = tk.IntVar(value=1)
        self.vd_target = tk.DoubleVar(value=0.10)
        self.vd_dof_i = tk.IntVar(value=0)
        self.vd_dof_j = tk.StringVar(value="")
        for label, var in [("Target mode", self.vd_mode),
                           ("Target ζ", self.vd_target),
                           ("DOF i (0-based)", self.vd_dof_i),
                           ("DOF j (blank=ground)", self.vd_dof_j)]:
            ttk.Label(topB, text=label).pack(side=tk.LEFT)
            ttk.Entry(topB, textvariable=var, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Button(topB, text="Size damper",
                   command=self._vd_run).pack(side=tk.LEFT, padx=8)
        self.vd_label = ttk.Label(b, text="", justify="left",
                                   font=("Consolas", 10))
        self.vd_label.pack(pady=4)

        # --- FPS isolator design ---
        c = ttk.Frame(snb); snb.add(c, text="Friction-pendulum isolator")
        topC = ttk.Frame(c); topC.pack(fill=tk.X, padx=6, pady=6)
        self.fps_mu = tk.DoubleVar(value=0.06)
        self.fps_W = tk.DoubleVar(value=10e6)
        self.fps_R = tk.DoubleVar(value=2.5)
        self.fps_uy = tk.DoubleVar(value=2e-3)
        for label, var in [("Friction µ", self.fps_mu),
                           ("Weight W [N]", self.fps_W),
                           ("Pendulum R [m]", self.fps_R),
                           ("u_y [m]", self.fps_uy)]:
            ttk.Label(topC, text=label).pack(side=tk.LEFT)
            ttk.Entry(topC, textvariable=var, width=10).pack(side=tk.LEFT, padx=4)
        ttk.Button(topC, text="Design", command=self._fps_run).pack(side=tk.LEFT, padx=8)
        self.fps_label = ttk.Label(c, text="", justify="left",
                                    font=("Consolas", 10))
        self.fps_label.pack(pady=4)
        self.fps_fig, self.fps_canvas = make_canvas(c)

    def _vd_run(self):
        try:
            dof_j_str = self.vd_dof_j.get().strip()
            dof_j = int(dof_j_str) if dof_j_str else None
            damper = ViscousDamper.optimal_for_mode(
                self.building, mode_n=self.vd_mode.get(),
                target_damping=self.vd_target.get(),
                dof_i=self.vd_dof_i.get(),
                dof_j=dof_j)
            self.vd_label.config(text=(
                f"Required c = {damper.c:,.1f} N·s/m\n"
                f"Between DOF {damper.dof_i} and "
                f"{damper.dof_j if damper.dof_j is not None else 'ground'}\n"
                f"To raise ζ_{self.vd_mode.get()} by {self.vd_target.get()*100:.1f} %\n\n"
                "Call ViscousDamper(c, dof_i, dof_j).add_to(system) to embed in C."))
        except Exception as exc:
            messagebox.showerror("Viscous damper", str(exc))

    def _fps_run(self):
        try:
            iso = FrictionPendulumIsolator(
                mu=self.fps_mu.get(), weight=self.fps_W.get(),
                radius=self.fps_R.get(), yield_disp=self.fps_uy.get())
            s = iso.summary()
            text = "\n".join(f"{k:>12} : {v}" for k, v in s.items())
            self.fps_label.config(text=text)
            # Plot a hysteresis loop with 3 cycles of 0.1 m amplitude
            u = np.concatenate([
                np.linspace(0, 0.1, 50), np.linspace(0.1, -0.1, 100),
                np.linspace(-0.1, 0.1, 100), np.linspace(0.1, -0.1, 100)])
            f = np.zeros_like(u)
            u_p = 0.0
            for i, ui in enumerate(u):
                f[i] = iso.restoring_force(ui, u_p)
                # crude plastic update
                f_y = iso.mu * iso.W
                el = iso.k1 * (ui - u_p)
                if abs(el) > f_y:
                    u_p += (el - np.sign(el)*f_y) / iso.k1
            self.fps_fig.clf()
            ax = self.fps_fig.add_subplot(111)
            ax.plot(u*1000, f/1000, "-", color="red")
            ax.grid(True); ax.set_xlabel("u [mm]"); ax.set_ylabel("F [kN]")
            ax.set_title(f"FPS isolator hysteresis (T_iso = {iso.effective_period():.2f} s)")
            self.fps_fig.tight_layout(); self.fps_canvas.draw()
        except Exception as exc:
            messagebox.showerror("FPS", str(exc))

    def _tmd_run(self):
        try:
            modal = self.modal
            omega1 = modal["omegas"][0]
            M_total = float(np.sum(np.diag(self.building.mass_matrix)))
            tmd = TunedMassDamper(
                main_mass=M_total,
                main_stiffness=omega1**2 * M_total,
                main_damping_ratio=self.zeta.get(),
                mass_ratio=self.tmd_mu.get())
            summ = tmd.summary()
            # Compare resonant DAF
            gamma = np.linspace(0.5, 1.5, 200)
            H_with = tmd.dynamic_magnification_with_tmd(gamma)
            H_bare = 1.0 / np.sqrt(
                (1 - gamma**2)**2 + (2 * self.zeta.get() * gamma)**2)
            self.tmd_label.config(text=(
                f"TMD mass     = {summ['TMD_mass_kg']/1000:.1f} t\n"
                f"TMD stiff    = {summ['TMD_stiffness_N_m']/1000:.1f} kN/m\n"
                f"f_opt        = {summ['tuning_ratio_f_opt']:.4f}\n"
                f"zeta_opt     = {summ['TMD_damping_ratio_zeta_opt']*100:.2f} %\n"
                f"peak H bare  = {H_bare.max():.2f}\n"
                f"peak H w/TMD = {H_with.max():.2f}\n"
                f"reduction    = {H_bare.max()/H_with.max():.1f}x"))
            self.tmd_fig.clf()
            ax = self.tmd_fig.add_subplot(111)
            ax.plot(gamma, H_bare, label="Bare")
            ax.plot(gamma, H_with, label="With TMD")
            ax.legend(); ax.grid(True)
            ax.set_xlabel("γ = Ω / ω₁"); ax.set_ylabel("|H|")
            ax.set_title(f"Den Hartog TMD, µ={self.tmd_mu.get():.2%}")
            self.tmd_fig.tight_layout(); self.tmd_canvas.draw()
        except Exception as exc:
            messagebox.showerror("TMD error", str(exc))

    # ============================================================
    # Tab 15 – PBEE / Loss
    # ============================================================
    def _tab_pbee(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.pb_drift = tk.DoubleVar(value=0.012)
        ttk.Label(top, text="Drift demand (fraction)").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.pb_drift, width=10).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Compute loss", command=self._pb_run).pack(side=tk.LEFT, padx=8)
        self.pb_label = ttk.Label(frame, text="", justify="left",
                                   font=("Consolas", 10))
        self.pb_label.pack(pady=4)
        self.pb_fig, self.pb_canvas = make_canvas(frame)

    def _pb_run(self):
        try:
            fc = FragilityCurve.hazus_drift_default()
            le = LossEstimator(fc)
            out = le.loss_given_edp(self.pb_drift.get())
            occ = out["occurrence_probs"]
            sev = fc.severity_at(self.pb_drift.get())
            self.pb_label.config(text=(
                f"Drift demand     = {self.pb_drift.get()*100:.3f} %\n"
                f"Most likely DS   = {sev}\n"
                f"E[repair cost]   = USD {out['expected_cost']:,.0f}\n"
                f"E[repair days]   = {out['expected_time_days']:.1f}\n"
                f"E[casualty rate] = {out['expected_casualty_rate']*100:.3f} %"))
            # Plot fragility
            drifts = np.linspace(0.0005, 0.10, 100)
            P = fc.exceedance_probs(drifts)
            self.pb_fig.clf()
            ax = self.pb_fig.add_subplot(111)
            labels = [ds.name for ds in fc.damage_states]
            for i, lbl in enumerate(labels):
                ax.plot(drifts * 100, P[:, i], label=lbl)
            ax.axvline(self.pb_drift.get() * 100, color="black",
                       linestyle="--", alpha=0.5, label="demand")
            ax.set_xlabel("Drift [%]"); ax.set_ylabel("P(DS ≥ ds_i)")
            ax.set_title("HAZUS-style fragility curves")
            ax.legend(); ax.grid(True)
            self.pb_fig.tight_layout(); self.pb_canvas.draw()
        except Exception as exc:
            messagebox.showerror("PBEE error", str(exc))

    # ============================================================
    # Tab 16 – Sections
    # ============================================================
    def _tab_sections(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.sec_shape = tk.StringVar(value="Rectangular")
        ttk.Label(top, text="Shape").pack(side=tk.LEFT)
        ttk.Combobox(top, textvariable=self.sec_shape,
                     values=["Rectangular", "Circular",
                             "HollowCircular", "HollowRectangular",
                             "IShape", "TShape"],
                     state="readonly", width=18).pack(side=tk.LEFT, padx=4)

        self.sec_inputs = ttk.LabelFrame(frame, text="Dimensions [m]")
        self.sec_inputs.pack(fill=tk.X, padx=6, pady=4)
        ttk.Button(frame, text="Compute", command=self._sec_run).pack(pady=4)
        self.sec_label = ttk.Label(frame, text="", justify="left",
                                    font=("Consolas", 10))
        self.sec_label.pack(pady=8)
        self.sec_shape.trace_add("write", lambda *a: self._sec_inputs())
        self._sec_inputs()

    def _sec_inputs(self):
        for w in self.sec_inputs.winfo_children(): w.destroy()
        s = self.sec_shape.get()
        self.sec_vars = {}
        if s == "Rectangular":
            specs = [("b", 0.30), ("h", 0.50)]
        elif s == "Circular":
            specs = [("d", 0.50)]
        elif s == "HollowCircular":
            specs = [("d_outer", 0.50), ("thickness", 0.01)]
        elif s == "HollowRectangular":
            specs = [("b", 0.30), ("h", 0.50), ("thickness", 0.01)]
        elif s == "IShape":
            specs = [("b_f (flange)", 0.30), ("t_f (flange)", 0.018),
                     ("h (depth)", 0.36), ("t_w (web)", 0.011)]
        elif s == "TShape":
            specs = [("b_f (flange)", 0.40), ("t_f (flange)", 0.05),
                     ("b_w (web)", 0.15), ("h_w (web)", 0.40)]
        else:
            specs = []
        for r, (label, default) in enumerate(specs):
            ttk.Label(self.sec_inputs, text=label).grid(row=r, column=0, sticky="w")
            var = tk.DoubleVar(value=default)
            ttk.Entry(self.sec_inputs, textvariable=var, width=12).grid(row=r, column=1)
            self.sec_vars[label] = var

    def _sec_run(self):
        try:
            s = self.sec_shape.get()
            v = {k: var.get() for k, var in self.sec_vars.items()}
            if s == "Rectangular":
                props = Rectangular.section(v["b"], v["h"])
            elif s == "Circular":
                props = Circular.section(v["d"])
            elif s == "HollowCircular":
                props = HollowCircular.section(v["d_outer"], v["thickness"])
            elif s == "HollowRectangular":
                props = HollowRectangular.section(v["b"], v["h"], v["thickness"])
            elif s == "IShape":
                props = IShape.section(v["b_f (flange)"], v["t_f (flange)"],
                                       v["h (depth)"], v["t_w (web)"])
            elif s == "TShape":
                props = TShape.section(v["b_f (flange)"], v["t_f (flange)"],
                                       v["b_w (web)"], v["h_w (web)"])
            else:
                raise ValueError(f"Unknown shape: {s}")
            self.sec_label.config(text=(
                f"A      = {props.A*1e4:.2f} cm²\n"
                f"I_x    = {props.I_x*1e8:.2f} cm⁴\n"
                f"I_y    = {props.I_y*1e8:.2f} cm⁴\n"
                f"S_x    = {props.S_x*1e6:.2f} cm³\n"
                f"Z_x    = {props.Z_x*1e6:.2f} cm³\n"
                f"r_x    = {props.radius_of_gyration_x*1000:.2f} mm\n\n"
                f"EI (steel) = {props.EI(200e9)/1e6:,.2f} kN·m²\n"
                f"ρA (steel) = {props.linear_density(7850):.2f} kg/m"))
        except Exception as exc:
            messagebox.showerror("Sections error", str(exc))

    # ============================================================
    # Tab 17 – ETABS live link
    # ============================================================
    def _tab_etabs(self, frame):
        ttk.Button(frame, text="Probe live ETABS / SAP2000",
                   command=self._et_run).pack(pady=8)
        self.et_label = ttk.Label(frame, text="", justify="left",
                                   font=("Consolas", 10))
        self.et_label.pack(pady=4)
        ttk.Label(frame, text=(
            "Requires CSi ETABS / SAP2000 running on this PC,\n"
            "with `comtypes` installed. If unavailable, the link\n"
            "returns 'available=False' without raising.")
            ).pack(pady=12)

    def _et_run(self):
        try:
            link = ETABSLink()
            if not link.available:
                self.et_label.config(text="No ETABS/SAP2000 instance found.")
                return
            periods = link.modal_periods()
            drifts = link.storey_drifts()
            self.et_label.config(text=(
                f"Linked OK.\n"
                f"Modal periods (s): {periods}\n"
                f"Storey drifts: {drifts}"))
        except Exception as exc:
            self.et_label.config(text=f"Link error: {exc}")


    # ============================================================
    # Tab 18 – Frame builder (2D FEM with SSI)
    # ============================================================
    def _tab_frame(self, frame):
        left = ttk.Frame(frame); left.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=6)
        right = ttk.Frame(frame); right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="Single-bay portal frame",
                  font=("TkDefaultFont", 9, "bold")).pack(pady=(0, 4))
        self.fr_h = tk.DoubleVar(value=3.0)
        self.fr_b = tk.DoubleVar(value=5.0)
        self.fr_E = tk.DoubleVar(value=200e9)
        self.fr_A = tk.DoubleVar(value=0.01)
        self.fr_I = tk.DoubleVar(value=8e-5)
        self.fr_rho = tk.DoubleVar(value=7850.0)
        self.fr_floor_mass = tk.DoubleVar(value=100e3)
        self.fr_kx_soil = tk.DoubleVar(value=0.0)        # 0 = no SSI
        self.fr_krot_soil = tk.DoubleVar(value=0.0)
        for label, var in [("Storey height h [m]", self.fr_h),
                           ("Bay width b [m]", self.fr_b),
                           ("E [N/m²]", self.fr_E),
                           ("Column A [m²]", self.fr_A),
                           ("Column I [m⁴]", self.fr_I),
                           ("Density ρ [kg/m³]", self.fr_rho),
                           ("Floor mass [kg]", self.fr_floor_mass),
                           ("Soil k_x [N/m] (0=fixed)", self.fr_kx_soil),
                           ("Soil k_rot [N·m] (0=fixed)", self.fr_krot_soil)]:
            row = ttk.Frame(left); row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=label, width=20).pack(side=tk.LEFT)
            ttk.Entry(row, textvariable=var, width=14).pack(side=tk.LEFT)
        ttk.Button(left, text="Build & analyse",
                   command=self._fr_run).pack(fill=tk.X, pady=8)
        self.fr_label = ttk.Label(left, text="", justify="left",
                                   font=("Consolas", 9))
        self.fr_label.pack(anchor="w")
        self.fr_fig, self.fr_canvas = make_canvas(right)

    def _fr_run(self):
        try:
            h, b = self.fr_h.get(), self.fr_b.get()
            E, A, I, rho = self.fr_E.get(), self.fr_A.get(), self.fr_I.get(), self.fr_rho.get()
            asm = FrameAssembler()
            asm.add_node(0, (0, 0))
            asm.add_node(1, (0, h))
            asm.add_node(2, (b, h))
            asm.add_node(3, (b, 0))
            asm.add_element(0, 1, E=E, A=A, I=I, rho=rho)         # left col
            asm.add_element(3, 2, E=E, A=A, I=I, rho=rho)         # right col
            asm.add_element(1, 2, E=E, A=A*5, I=I*5, rho=rho)     # beam
            # Boundary conditions / SSI
            kx = self.fr_kx_soil.get()
            kr = self.fr_krot_soil.get()
            if kx <= 0 and kr <= 0:
                asm.fix_node(0, dofs=("u", "v", "rot"))
                asm.fix_node(3, dofs=("u", "v", "rot"))
            else:
                # Vertical always pinned, horizontal & rotation via springs
                asm.fix_node(0, dofs=("v",))
                asm.fix_node(3, dofs=("v",))
                if kx > 0:
                    asm.add_node_spring(0, "u", kx)
                    asm.add_node_spring(3, "u", kx)
                else:
                    asm.fix_node(0, dofs=("u",)); asm.fix_node(3, dofs=("u",))
                if kr > 0:
                    asm.add_node_spring(0, "rot", kr)
                    asm.add_node_spring(3, "rot", kr)
                else:
                    asm.fix_node(0, dofs=("rot",)); asm.fix_node(3, dofs=("rot",))
            # Floor mass on the two top nodes (lateral DOF)
            mf = self.fr_floor_mass.get()
            asm.add_point_mass(1, "u", mf/2)
            asm.add_point_mass(2, "u", mf/2)
            sys_fe = asm.to_mdof_system(lumped=False)
            omegas, phi = sys_fe.perform_modal_analysis()
            T_arr = 2*np.pi / np.where(omegas > 0, omegas, np.inf)
            # Lateral stiffness from omega1 and floor mass
            k_lat = omegas[0]**2 * mf
            text = "Modes:\n"
            for i, (w, T) in enumerate(zip(omegas[:5], T_arr[:5])):
                text += f"  {i+1}: ω={w:.3f} rad/s, T={T:.3f} s\n"
            text += (f"\nLateral stiffness k = {k_lat/1e3:.1f} kN/m\n"
                     f"Per UPC Ex.1(b): k_rigid_beam = 24EI/h³ = "
                     f"{24*E*I/h**3/1e3:.1f} kN/m")
            self.fr_label.config(text=text)
            # Draw frame skeleton
            self.fr_fig.clf()
            ax = self.fr_fig.add_subplot(111)
            for elt in asm.elements:
                ax.plot([elt.xa, elt.xb], [elt.ya, elt.yb], 'k-', lw=2)
            for nid, (x, y) in asm.nodes.items():
                ax.plot(x, y, 'ro', markersize=8)
                ax.annotate(f"  {nid}", (x, y), color="red")
            ax.set_aspect("equal")
            ax.grid(True)
            ax.set_xlim(-b*0.2, b*1.2); ax.set_ylim(-h*0.2, h*1.3)
            ax.set_title("Frame layout (red = nodes)")
            self.fr_fig.tight_layout(); self.fr_canvas.draw()
        except Exception as exc:
            messagebox.showerror("Frame builder", str(exc) + "\n" + traceback.format_exc())

    # ============================================================
    # Tab 19 – Signal & Fourier (FFT, filter, walking pulse, Fourier)
    # ============================================================
    def _tab_signal(self, frame):
        # Sub-notebook with 3 modes
        snb = ttk.Notebook(frame); snb.pack(fill=tk.BOTH, expand=True)
        # ---- Mode A: FFT/filter on record ----
        a = ttk.Frame(snb); snb.add(a, text="FFT / filter on record")
        topA = ttk.Frame(a); topA.pack(fill=tk.X, padx=6, pady=6)
        self.sig_low = tk.DoubleVar(value=0.1)
        self.sig_high = tk.DoubleVar(value=15.0)
        ttk.Label(topA, text="Lowcut [Hz]").pack(side=tk.LEFT)
        ttk.Entry(topA, textvariable=self.sig_low, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Label(topA, text="Highcut [Hz]").pack(side=tk.LEFT)
        ttk.Entry(topA, textvariable=self.sig_high, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Button(topA, text="Compute", command=self._sig_run).pack(side=tk.LEFT, padx=8)
        self.sig_fig, self.sig_canvas = make_canvas(a)

        # ---- Mode B: Walking pulse + Fourier ----
        b = ttk.Frame(snb); snb.add(b, text="Walking pulse / Fourier")
        topB = ttk.Frame(b); topB.pack(fill=tk.X, padx=6, pady=6)
        self.wp_weight = tk.DoubleVar(value=75*9.81)
        self.wp_freq = tk.DoubleVar(value=2.0)
        self.wp_alpha = tk.DoubleVar(value=0.5)
        self.wp_nterms = tk.IntVar(value=4)
        for label, var in [("Weight [N]", self.wp_weight),
                           ("Walk freq [Hz]", self.wp_freq),
                           ("Contact ratio α", self.wp_alpha),
                           ("# Fourier terms", self.wp_nterms)]:
            ttk.Label(topB, text=label).pack(side=tk.LEFT)
            ttk.Entry(topB, textvariable=var, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Button(topB, text="Decompose", command=self._wp_run).pack(side=tk.LEFT, padx=8)
        self.wp_label = ttk.Label(b, text="", font=("Consolas", 9), justify="left")
        self.wp_label.pack(anchor="w", padx=8)
        self.wp_fig, self.wp_canvas = make_canvas(b)

        # ---- Mode C: SDOF response to walking pulse ----
        c = ttk.Frame(snb); snb.add(c, text="SDOF response to walking pulse")
        topC = ttk.Frame(c); topC.pack(fill=tk.X, padx=6, pady=6)
        self.hp_T = tk.DoubleVar(value=0.5)   # Floor period
        self.hp_z = tk.DoubleVar(value=0.03)
        ttk.Label(topC, text="Floor T [s]").pack(side=tk.LEFT)
        ttk.Entry(topC, textvariable=self.hp_T, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Label(topC, text="ζ").pack(side=tk.LEFT)
        ttk.Entry(topC, textvariable=self.hp_z, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Button(topC, text="Solve", command=self._hp_run).pack(side=tk.LEFT, padx=8)
        self.hp_fig, self.hp_canvas = make_canvas(c)

    def _sig_run(self):
        rec = self.load_record()
        if rec is None:
            messagebox.showerror("No record", "Load an accelerogram first."); return
        acc, dt, _ = rec
        # Baseline correction
        acc_b = SignalProcessor.baseline_correction(acc)
        # Band-pass filter
        try:
            acc_f = SignalProcessor.apply_butterworth_filter(
                acc_b, dt, low_cut=self.sig_low.get(),
                high_cut=self.sig_high.get())
        except Exception:
            acc_f = acc_b
        # FFT of original vs filtered
        f_o, A_o = SignalProcessor.get_fft(acc, dt)
        f_f, A_f = SignalProcessor.get_fft(acc_f, dt)
        self.sig_fig.clf()
        ax1 = self.sig_fig.add_subplot(2, 1, 1)
        t = np.arange(len(acc)) * dt
        ax1.plot(t, acc, label="Original", color="gray")
        ax1.plot(t, acc_f, label="Filtered", color="tab:blue")
        ax1.legend(); ax1.grid(True); ax1.set_xlabel("Time [s]")
        ax1.set_ylabel("Accel [m/s²]")
        ax2 = self.sig_fig.add_subplot(2, 1, 2)
        ax2.plot(f_o, A_o, label="Original", color="gray", alpha=0.6)
        ax2.plot(f_f, A_f, label="Filtered", color="tab:blue")
        ax2.set_xlim(0, min(50, max(self.sig_high.get()*2, 10)))
        ax2.set_xlabel("Frequency [Hz]"); ax2.set_ylabel("|FFT|")
        ax2.grid(True); ax2.legend()
        self.sig_fig.tight_layout(); self.sig_canvas.draw()

    def _wp_run(self):
        try:
            pulse = WalkingPulse(weight=self.wp_weight.get(),
                                 frequency=self.wp_freq.get(),
                                 contact_ratio=self.wp_alpha.get())
            Tf = 1.0 / self.wp_freq.get()
            t = np.linspace(0, 4*Tf, 800)
            F = pulse(t)
            a0, an, bn, Om = FourierSeries.decompose(
                F, t, n_terms=self.wp_nterms.get(), period=Tf)
            F_n, phi_n = FourierSeries.harmonics_amplitude_phase(an, bn)
            F_recon = FourierSeries.reconstruct(a0, an, bn, Om, t)
            text = f"F_avg = a0/2 = {a0/2:.1f} N\n"
            for i, (Fn, ph) in enumerate(zip(F_n, phi_n)):
                text += (f"  Harm {i+1}: F = {Fn:.1f} N, F/F_avg = "
                         f"{Fn/(a0/2):.2f}, φ = {np.rad2deg(ph):.1f}°\n")
            self.wp_label.config(text=text)
            self.wp_fig.clf()
            ax = self.wp_fig.add_subplot(111)
            ax.plot(t, F, label="Original pulse", color="black")
            ax.plot(t, F_recon, label=f"{self.wp_nterms.get()} harmonics",
                    color="red")
            ax.legend(); ax.grid(True); ax.set_xlabel("Time [s]")
            ax.set_ylabel("Force [N]")
            self.wp_fig.tight_layout(); self.wp_canvas.draw()
        except Exception as exc:
            messagebox.showerror("Fourier", str(exc))

    def _hp_run(self):
        try:
            pulse = WalkingPulse(weight=self.wp_weight.get(),
                                 frequency=self.wp_freq.get(),
                                 contact_ratio=self.wp_alpha.get())
            Tf = 1.0 / self.wp_freq.get()
            t = np.linspace(0, 8*Tf, 1600)
            F = pulse(t)
            a0, an, bn, Om = FourierSeries.decompose(
                F, t, n_terms=self.wp_nterms.get(), period=Tf)
            # Build a unit-mass SDOF with the given floor period
            omega_f = 2*np.pi / self.hp_T.get()
            sdof_floor = SDOFSystem(mass=1.0, stiffness=omega_f**2,
                                    damping_ratio=self.hp_z.get())
            u_ss = HarmonicSDOFResponse.steady_state(sdof_floor, t, a0, an, bn, Om)
            self.hp_fig.clf()
            ax = self.hp_fig.add_subplot(111)
            ax.plot(t, u_ss*1000)
            ax.set_xlabel("Time [s]"); ax.set_ylabel("Floor disp [mm/unit mass]")
            ax.set_title(f"Steady-state response, walking @ {self.wp_freq.get()} Hz")
            ax.grid(True)
            self.hp_fig.tight_layout(); self.hp_canvas.draw()
        except Exception as exc:
            messagebox.showerror("Walking response", str(exc))

    # ============================================================
    # Tab 20 – MDOF tools (Ritz, Static condensation, Caughey damping)
    # ============================================================
    def _tab_mdof_tools(self, frame):
        snb = ttk.Notebook(frame); snb.pack(fill=tk.BOTH, expand=True)
        # ---- Ritz reduction ----
        a = ttk.Frame(snb); snb.add(a, text="Ritz-Rayleigh reduction")
        topA = ttk.Frame(a); topA.pack(fill=tk.X, padx=6, pady=6)
        self.rz_kind = tk.StringVar(value="linear")
        ttk.Label(topA, text="Trial vectors").pack(side=tk.LEFT)
        ttk.Combobox(topA, textvariable=self.rz_kind,
                     values=["linear", "linear+quadratic"],
                     state="readonly", width=18).pack(side=tk.LEFT, padx=4)
        ttk.Button(topA, text="Reduce", command=self._rz_run).pack(side=tk.LEFT, padx=8)
        self.rz_label = ttk.Label(a, text="", font=("Consolas", 9), justify="left")
        self.rz_label.pack(anchor="w", padx=8, pady=8)

        # ---- Static condensation ----
        b = ttk.Frame(snb); snb.add(b, text="Static condensation (Guyan)")
        topB = ttk.Frame(b); topB.pack(fill=tk.X, padx=6, pady=6)
        self.sc_masters = tk.StringVar(value="0,1,2")
        ttk.Label(topB, text="Master DOF indices (comma)").pack(side=tk.LEFT)
        ttk.Entry(topB, textvariable=self.sc_masters, width=20).pack(side=tk.LEFT, padx=4)
        ttk.Button(topB, text="Condense", command=self._sc_run).pack(side=tk.LEFT, padx=8)
        self.sc_label = ttk.Label(b, text="", font=("Consolas", 9), justify="left")
        self.sc_label.pack(anchor="w", padx=8, pady=8)

        # ---- Caughey damping ----
        c = ttk.Frame(snb); snb.add(c, text="Caughey damping (per-mode)")
        topC = ttk.Frame(c); topC.pack(fill=tk.X, padx=6, pady=6)
        self.ca_modes = tk.StringVar(value="1, 2")
        self.ca_zetas = tk.StringVar(value="0.03, 0.05")
        ttk.Label(topC, text="Modes (1-based)").pack(side=tk.LEFT)
        ttk.Entry(topC, textvariable=self.ca_modes, width=12).pack(side=tk.LEFT, padx=4)
        ttk.Label(topC, text="Target ζ").pack(side=tk.LEFT)
        ttk.Entry(topC, textvariable=self.ca_zetas, width=14).pack(side=tk.LEFT, padx=4)
        ttk.Button(topC, text="Build C", command=self._ca_run).pack(side=tk.LEFT, padx=8)
        self.ca_label = ttk.Label(c, text="", font=("Consolas", 9), justify="left")
        self.ca_label.pack(anchor="w", padx=8, pady=8)

    def _rz_run(self):
        try:
            n = self.n_stories.get()
            if self.rz_kind.get() == "linear":
                R = [RitzRayleighReduction.linear_height(n)]
            else:
                R = [RitzRayleighReduction.linear_height(n),
                     RitzRayleighReduction.quadratic_height(n)]
            red = RitzRayleighReduction(self.building, R)
            omegas, periods, modes = red.solve()
            text = f"Reduced system: {len(R)} trial vector(s).\n\n"
            text += "Reduced modes:\n"
            for i, (w, T) in enumerate(zip(omegas, periods)):
                text += f"  Mode {i+1}: ω = {w:.4f} rad/s, T = {T:.4f} s\n"
            text += (f"\nReference (exact, mode 1): "
                     f"ω = {self.modal['omegas'][0]:.4f} rad/s\n"
                     f"Relative error: "
                     f"{abs(omegas[0] - self.modal['omegas'][0]) / self.modal['omegas'][0] * 100:.2f} %")
            self.rz_label.config(text=text)
        except Exception as exc:
            messagebox.showerror("Ritz", str(exc))

    def _sc_run(self):
        try:
            masters = [int(x) for x in self.sc_masters.get().split(",") if x.strip()]
            M_r, K_r, T = StaticCondensation.reduce(
                self.building.mass_matrix, self.building.stiffness_matrix, masters)
            from scipy.linalg import eigh
            eigvals, _ = eigh(K_r, M_r)
            omegas_r = np.sqrt(np.maximum(eigvals, 0))
            text = (f"Original DOFs: {self.building.mass_matrix.shape[0]}\n"
                    f"Master DOFs:   {len(masters)}\n"
                    f"Slave DOFs:    {self.building.mass_matrix.shape[0] - len(masters)}\n\n"
                    f"Reduced eigenfrequencies (rad/s):\n")
            for i, w in enumerate(omegas_r):
                text += f"  Mode {i+1}: ω = {w:.4f} rad/s\n"
            text += "\nOriginal:\n"
            for i, w in enumerate(self.modal["omegas"][:len(masters)]):
                text += f"  Mode {i+1}: ω = {w:.4f} rad/s\n"
            self.sc_label.config(text=text)
        except Exception as exc:
            messagebox.showerror("Condensation", str(exc))

    def _ca_run(self):
        try:
            modes = [int(x) - 1 for x in self.ca_modes.get().split(",") if x.strip()]
            zetas = [float(x) for x in self.ca_zetas.get().split(",") if x.strip()]
            if len(modes) != len(zetas):
                raise ValueError("Modes and ζ lists must have same length")
            C = CaugheyDamping.build(
                self.building.mass_matrix, self.building.stiffness_matrix,
                modes=modes, omegas=self.modal["omegas"], zetas=zetas)
            # Verify modal damping ratios
            phi = self.modal["phi"]
            text = "Caughey C built. Check modal damping ratios:\n"
            for n in range(min(5, len(self.modal["omegas"]))):
                phi_n = phi[:, n]
                wn = self.modal["omegas"][n]
                z_act = phi_n.T @ C @ phi_n / (2 * wn)
                target = zetas[modes.index(n)] if n in modes else None
                text += (f"  Mode {n+1} (ω={wn:.3f}): "
                         f"ζ = {z_act*100:.3f} %"
                         + (f" (target {target*100:.1f} %)" if target is not None else "")
                         + "\n")
            # Persist on building for use in subsequent analyses
            self.building.damping_matrix = C
            text += "\nC matrix is now active on the global building model."
            self.ca_label.config(text=text)
        except Exception as exc:
            messagebox.showerror("Caughey", str(exc))

    # ============================================================
    # Tab 21 – Animation (Visualizer.animate_building)
    # ============================================================
    def _tab_animation(self, frame):
        top = ttk.Frame(frame); top.pack(fill=tk.X, padx=6, pady=6)
        self.an_scale = tk.DoubleVar(value=50.0)
        self.an_save_path = tk.StringVar(value="")
        ttk.Label(top, text="Visual scale").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.an_scale, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Run + animate",
                   command=self._an_run).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="Save GIF...",
                   command=self._an_save).pack(side=tk.LEFT, padx=4)
        self.an_label = ttk.Label(frame, text=(
            "Click 'Run + animate' to play a slow-motion preview of the building "
            "moving under the loaded record. Use 'Save GIF...' to write to disk."))
        self.an_label.pack(pady=8)
        self.an_fig, self.an_canvas = make_canvas(frame)
        self._an_ani = None

    def _an_run(self):
        rec = self.load_record()
        if rec is None:
            messagebox.showerror("No record", "Load an accelerogram first."); return
        try:
            acc, dt, _ = rec
            n = self.n_stories.get()
            t = np.arange(len(acc)) * dt
            F = (-self.building.mass_matrix @ np.outer(acc, np.ones(n)).T).T
            u, _, _ = DirectSolver.solve_mdof_newmark(self.building, t, F)
            heights = np.arange(1, n + 1) * 3.0
            scale = self.an_scale.get()
            self.an_fig.clf()
            ax = self.an_fig.add_subplot(111)
            xlim = max(np.abs(u).max() * scale * 1.5, 0.5)
            ax.set_xlim(-xlim, xlim); ax.set_ylim(0, heights.max() * 1.1)
            ax.grid(True); ax.set_xlabel("Lateral displacement [m]")
            ax.set_ylabel("Height [m]")
            line, = ax.plot([], [], "o-", lw=3, markersize=10, color="blue")
            time_text = ax.text(0.05, 0.95, "", transform=ax.transAxes)
            frames_idx = list(range(0, len(t), max(1, len(t) // 200)))
            def update(i):
                x = np.concatenate(([0], u[i, :] * scale))
                y = np.concatenate(([0], heights))
                line.set_data(x, y)
                time_text.set_text(f"t = {t[i]:.2f} s")
                return line, time_text
            from matplotlib.animation import FuncAnimation
            self._an_ani = FuncAnimation(self.an_fig, update,
                                          frames=frames_idx, interval=40,
                                          blit=True)
            self._an_u = u
            self._an_t = t
            self.an_canvas.draw()
        except Exception as exc:
            messagebox.showerror("Animation", str(exc))

    def _an_save(self):
        if self._an_ani is None:
            messagebox.showinfo("Animate first",
                                 "Click 'Run + animate' before saving."); return
        path = filedialog.asksaveasfilename(
            title="Save animation",
            defaultextension=".gif",
            filetypes=[("GIF", "*.gif"), ("MP4", "*.mp4")])
        if not path:
            return
        try:
            self.set_status("Saving animation (this can take a while)...")
            self.root.update_idletasks()
            if path.lower().endswith(".gif"):
                from matplotlib.animation import PillowWriter
                self._an_ani.save(path, writer=PillowWriter(fps=20))
            else:
                self._an_ani.save(path, fps=20)
            messagebox.showinfo("Saved", f"Animation saved to:\n{path}")
            self.set_status(f"Animation saved: {os.path.basename(path)}")
        except Exception as exc:
            messagebox.showerror("Save animation", str(exc))


def main():
    root = tk.Tk()
    try:
        # nicer ttk theme on Windows
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
    except Exception:
        pass
    DynamicsApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
