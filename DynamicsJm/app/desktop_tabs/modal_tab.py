"""Tab Modal — usa dynamicsjm.services.analysis sin lógica Tk acoplada."""
from __future__ import annotations
import logging
import tkinter as tk
from tkinter import ttk, messagebox

from dynamicsjm.services.analysis import (
    ShearBuildingInput, ModalSummary, compute_modal,
)
from dynamicsjm.exceptions import DynamicsJmError

log = logging.getLogger("dynamicsjm.desktop.modal_tab")


class ModalTab:
    """Construye y maneja la pestaña de análisis modal."""

    def __init__(self, parent: ttk.Notebook) -> None:
        self.frame = ttk.Frame(parent)
        parent.add(self.frame, text="Modal (MVC)")
        self._build()

    def _build(self) -> None:
        # Inputs mínimos
        row = ttk.Frame(self.frame); row.pack(fill=tk.X, padx=8, pady=8)
        ttk.Label(row, text="N pisos:").pack(side=tk.LEFT)
        self.var_n = tk.IntVar(value=3)
        ttk.Spinbox(row, from_=1, to=50, textvariable=self.var_n,
                    width=6).pack(side=tk.LEFT, padx=4)
        ttk.Label(row, text="Masa/piso (kg):").pack(side=tk.LEFT)
        self.var_m = tk.DoubleVar(value=1000.0)
        ttk.Entry(row, textvariable=self.var_m, width=10).pack(side=tk.LEFT)
        ttk.Label(row, text="Rigidez/piso (N/m):").pack(side=tk.LEFT)
        self.var_k = tk.DoubleVar(value=1e7)
        ttk.Entry(row, textvariable=self.var_k, width=10).pack(side=tk.LEFT)

        ttk.Button(self.frame, text="Calcular Modal",
                   command=self._on_compute).pack(pady=8)

        self.txt = tk.Text(self.frame, height=14)
        self.txt.pack(fill=tk.BOTH, expand=True, padx=8)

    def _on_compute(self) -> None:
        """Evento puro: lee inputs → llama servicio → renderiza."""
        try:
            inp = ShearBuildingInput(
                n_stories=self.var_n.get(),
                mass_per_floor=self.var_m.get(),
                stiffness_per_floor=self.var_k.get(),
                damping_ratio=0.05,
            )
            res = compute_modal(inp)
            self._render(res)
            log.info("Modal computed: %d modos", len(res.periods))
        except DynamicsJmError as exc:
            log.warning("Modal computation failed: %s", exc)
            messagebox.showerror("Modal", str(exc))
        except Exception as exc:  # pragma: no cover — defensivo
            log.exception("Unexpected error in modal")
            messagebox.showerror("Modal", f"Error inesperado: {exc}")

    def _render(self, res: ModalSummary) -> None:
        self.txt.delete("1.0", tk.END)
        lines = ["MODOS NORMALES", "-" * 40]
        for i, (T, m) in enumerate(zip(res.periods, res.meff_percentage), 1):
            lines.append(f"Modo {i}: T={T:.3f}s  Meff={m*100:.1f}%")
        lines += ["", f"Masa total: {res.total_mass:.0f} kg"]
        self.txt.insert("1.0", "\n".join(lines))
