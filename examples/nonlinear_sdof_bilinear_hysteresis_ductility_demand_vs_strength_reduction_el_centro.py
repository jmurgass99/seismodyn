"""Oscilador elastoplástico bajo El Centro: lazos de histéresis, energía disipada y demanda de ductilidad al reducir la resistencia (Chopra cap. 7).

Oscilador de 1 t y T = 0,5 s (ξ = 5 %) bajo El Centro escalado a 0,5 g. Primero el elástico:
fuerza máxima f_el. Después el bilineal con retorno-mapeo (`NonlinearSDOF`) para
f_y = f_el/R con R = 1,5, 2, 3, 4 y 6: desplazamiento máximo, ductilidad μ = u_máx/u_y,
energía histerética ∫f_s du frente a la energía de entrada, y la comprobación de que la fuerza
nunca supera la cota de la ley cinemática (|f_s| ≤ f_y + α·k·(u_máx − u_y); f_y si α = 0). Con α = 0,05 de
endurecimiento la ductilidad baja algo respecto al elastoplástico perfecto.

Ejecutar:  python examples/nonlinear_sdof_bilinear_hysteresis_ductility_demand_vs_strength_reduction_el_centro.py
"""
from pathlib import Path

import numpy as np

from seismodyn import DirectSolver, NonlinearSDOF, SDOFSystem
from seismodyn.analysis.transient_csv import parse_accelerogram

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
M, T, XI, PGA_G = 1000.0, 0.5, 0.05, 0.5


def main() -> None:
    ag = REC.a_g * 9.81 * (PGA_G / REC.pga_g)
    t = REC.t
    k = (2 * np.pi / T) ** 2 * M
    F = -M * ag
    el = SDOFSystem(mass=M, stiffness=k, damping_ratio=XI)
    u_el, _, _ = DirectSolver.newmark_beta(el, t, F)
    f_el = k * np.max(np.abs(u_el))
    print(f"Oscilador m = {M:.0f} kg, T = {T} s, k = {k / 1e3:.1f} kN/m, El Centro a {PGA_G} g: elástico u_máx = {np.max(np.abs(u_el)) * 1e3:.1f} mm, f_el = {f_el / 1e3:.1f} kN\n")
    print(f"  {'R':>4} {'α':>5} {'f_y [kN]':>8} {'u_y [mm]':>8} {'u_máx [mm]':>10} {'μ':>6} {'u_máx/u_el':>10} {'E_hist/E_in':>11} {'cota f_s':>8}")
    for alpha in (0.0, 0.05):
        for R in (1.5, 2.0, 3.0, 4.0, 6.0):
            nl = NonlinearSDOF(mass=M, stiffness=k, damping_ratio=XI, yield_force=f_el / R, post_yield_ratio=alpha)
            u, v, fs = nl.solve_newmark_nonlinear(t, F)
            uy = nl.yield_displacement
            E_hist = float(np.sum(0.5 * (fs[1:] + fs[:-1]) * np.diff(u)))
            E_in = float(-np.sum(0.5 * (F[1:] * v[1:] + F[:-1] * v[:-1]) * REC.dt)) * -1.0
            # Cota de la ley cinemática: |f_s| nunca supera f_y + α·k·(u_máx − u_y) (y f_y si α = 0)
            ok = np.max(np.abs(fs)) <= nl.yield_force + alpha * k * max(0.0, np.max(np.abs(u)) - uy) + 1e-6
            print(f"  {R:4.1f} {alpha:5.2f} {f_el / R / 1e3:8.1f} {uy * 1e3:8.1f} {np.max(np.abs(u)) * 1e3:10.1f} {np.max(np.abs(u)) / uy:6.2f} {np.max(np.abs(u)) / np.max(np.abs(u_el)):10.2f} {E_hist / max(abs(E_in), 1e-9):11.2f} {str(bool(ok)):>8}")
        print()
    print("Con T = 0,5 s (región sensible a la velocidad) el desplazamiento máximo apenas depende de R (regla de igual desplazamiento) y la ductilidad crece casi como R; "
          "la energía histerética absorbe la mitad o más de la entrada cuando R ≥ 3. El endurecimiento del 5 % recorta μ sin cambiar el cuadro.")


if __name__ == "__main__":
    main()
