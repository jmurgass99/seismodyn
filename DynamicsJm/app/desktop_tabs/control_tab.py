"""Tab Control — diseño rápido de TMD usando servicios."""
from __future__ import annotations
import logging
import tkinter as tk
from tkinter import ttk, messagebox

from dynamicsjm.services.control import TMDInput, design_tmd
from dynamicsjm.exceptions import DynamicsJmError

log = logging.getLogger("dynamicsjm.desktop.control_tab")


class ControlTab:
    """Tab de diseño TMD básico."""

    def __init__(self, parent: ttk.Notebook) -> None:
        self.frame = ttk.Frame(parent)
        parent.add(self.frame, text="Control TMD (MVC)")
        self._build()

    def _build(self) -> None:
        row = ttk.Frame(self.frame); row.pack(fill=tk.X, padx=8, pady=8)
        ttk.Label(row, text="Masa primaria (kg):").pack(side=tk.LEFT)
        self.var_m = tk.DoubleVar(value=10000.0)
        ttk.Entry(row, textvariable=self.var_m, width=12).pack(side=tk.LEFT)
        ttk.Label(row, text="ω primaria (rad/s):").pack(side=tk.LEFT)
        self.var_w = tk.DoubleVar(value=10.0)
        ttk.Entry(row, textvariable=self.var_w, width=10).pack(side=tk.LEFT)
        ttk.Label(row, text="μ (ratio):").pack(side=tk.LEFT)
        self.var_mu = tk.DoubleVar(value=0.02)
        ttk.Entry(row, textvariable=self.var_mu, width=8).pack(side=tk.LEFT)

        ttk.Button(self.frame, text="Diseñar TMD (Den Hartog)",
                   command=self._on_design).pack(pady=8)

        self.txt = tk.Text(self.frame, height=10)
        self.txt.pack(fill=tk.BOTH, expand=True, padx=8)

    def _on_design(self) -> None:
        try:
            d = design_tmd(TMDInput(
                primary_mass=self.var_m.get(),
                primary_omega=self.var_w.get(),
                mass_ratio=self.var_mu.get(),
            ))
            self.txt.delete("1.0", tk.END)
            self.txt.insert("1.0",
                f"TMD óptimo (Den Hartog):\n"
                f"  m_d = {d.mass:.2f} kg\n"
                f"  k_d = {d.stiffness:.2f} N/m\n"
                f"  c_d = {d.damping:.2f} N·s/m\n"
                f"  f_opt = {d.optimal_freq_ratio:.4f}\n")
            log.info("TMD designed: m_d=%.2f", d.mass)
        except DynamicsJmError as exc:
            log.warning("TMD design failed: %s", exc)
            messagebox.showerror("TMD", str(exc))
