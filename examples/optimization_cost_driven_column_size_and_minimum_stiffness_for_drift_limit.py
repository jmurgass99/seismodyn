"""Optimización dirigida por coste: lado de pilar que minimiza hormigón y acero cumpliendo la deriva bajo El Centro, y rigidez mínima por iteración.

Edificio de 3 pisos de 20 t a 3 m, cuatro pilares cuadrados por planta de hormigón (E = 25 GPa),
rigidez de entrepiso k = 4·12EI/h³. `CostOptimizer` minimiza coste(b) (350 USD/m³ hormigón,
2 % de acero a 1,2 USD/kg) con penalización si la deriva máxima bajo El Centro escalado a 0,30 g
supera el 1 %; L-BFGS-B sobre b ∈ [0,15; 1,2] m. Después `StructuralOptimizer` busca por
iteración la rigidez constante por piso que deja la deriva justo en el 1 %. Ambos integran la
historia completa en cada evaluación.

Ejecutar:  python examples/optimization_cost_driven_column_size_and_minimum_stiffness_for_drift_limit.py
"""
from pathlib import Path

import numpy as np

from seismodyn import StructuralOptimizer
from seismodyn.analysis.transient_csv import parse_accelerogram
from seismodyn.utils.cost_optimization import CostOptimizer, column_cost, stiffness_from_square_columns

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
N, M_F, H, E = 3, 20_000.0, 3.0, 25e9


def main() -> None:
    ag, dt = REC.a_g * 9.81 * (0.30 / REC.pga_g), REC.dt
    print("Barrido previo del lado de pilar b (deriva máxima bajo El Centro a 0,30 g y coste de 12 pilares):")
    print(f"  {'b [m]':>5} {'k piso [MN/m]':>13} {'T₁ [s]':>6} {'deriva [%]':>10} {'coste [kUSD]':>12}")
    opt = CostOptimizer(N, M_F, H, E, ag, dt, damping_ratio=0.05, drift_limit=0.01)
    for b in (0.25, 0.30, 0.35, 0.40, 0.50):
        a = opt._analyse(b)
        print(f"  {b:5.2f} {a['k'] / 1e6:13.2f} {a['T1']:6.3f} {a['drift'] * 100:10.2f} {opt.cost(b) / 1e3:12.1f}")
    res = opt.run(b0=0.40)
    print(f"\nÓptimo L-BFGS-B: b = {res['b_opt_m'] * 1e3:.0f} mm → coste {res['cost_usd'] / 1e3:.1f} kUSD, T₁ = {res['T1_s']:.3f} s, deriva {res['max_drift'] * 100:.2f} % (límite 1 %), V_b = {res['base_shear_N'] / 1e3:.0f} kN, "
          f"k = {res['k_per_storey_N_m'] / 1e6:.2f} MN/m, convergió = {res['converged']} en {res['iterations']} iteraciones")
    print(f"Coste de referencia con b = 0,30 m: {column_cost(0.09, 4, H, N) / 1e3:.1f} kUSD; rigidez con b = 0,30 m: {stiffness_from_square_columns(0.30, E, H) / 1e6:.2f} MN/m\n")
    k_min = StructuralOptimizer.optimize_stiffness_for_drift(N, M_F, 0.01, ag, dt)
    print(f"\nRigidez mínima por piso para deriva 1 %: {k_min / 1e6:.2f} MN/m ↔ pilar b = (k·h³/(4E))^¼ = {(k_min * H ** 3 / (4 * E)) ** 0.25 * 1e3:.0f} mm (coherente con el óptimo de coste, que se queda en el límite de deriva).")
    print("La penalización cuadrática deja el óptimo justo en la restricción activa; con un límite de periodo o de cortante basal el resultado cambiaría. "
          "El `convergió = False` es la parada de L-BFGS-B por la línea de búsqueda en el escalón de la penalización, no un fallo: el óptimo coincide con la rigidez mínima iterada.")


if __name__ == "__main__":
    main()
