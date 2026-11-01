"""Análisis dinámico incremental (IDA) de un edificio cortante de 4 pisos bajo El Centro escalado: curva PGA–deriva y detección de colapso.

Cuatro pisos de 15 t y 12 MN/m (T₁ ≈ 0,64 s), alturas de 3 m. El registro se escala a
PGA = 0,1…2,0 g y `IncrementalDynamicAnalysis.run` integra cada nivel con Newmark; la
curva IM–EDP es PGA frente a deriva máxima de entrepiso y el barrido se detiene al superar el
4 % (colapso numérico). El modelo es lineal, así que la deriva crece en proporción a la PGA: la
curva IDA es una recta y el «colapso» es el cruce del umbral, no una inestabilidad. Se compara
con `services.run_ida` (misma física, resumen serializable) y se marcan los umbrales de
servicio (1 %) y de daño (2,5 %).

Ejecutar:  python examples/ida_four_storey_shear_building_el_centro_scaled_drift_curve_and_collapse.py
"""
from pathlib import Path

import numpy as np

from seismodyn import BuildingGenerator, IncrementalDynamicAnalysis
from seismodyn.analysis.transient_csv import parse_accelerogram
from seismodyn.services.analysis import ShearBuildingInput, run_ida

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
N, M, K, H = 4, 15_000.0, 12.0e6, 3.0
PGAS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0]


def main() -> None:
    ag, dt = REC.a_g * 9.81, REC.dt
    b = BuildingGenerator.create_shear_building(N, M, K, damping_ratio=0.05)
    print(f"Edificio {N} × {M / 1e3:.0f} t, k = {K / 1e6:.0f} MN/m: T₁ = {b.compute_modal_properties()['periods'][0]:.3f} s; El Centro (PGA original {REC.pga_g:.3f} g) escalado a {PGAS} g\n")
    data = IncrementalDynamicAnalysis(b, ag, dt).run(PGAS, heights=np.full(N, H))
    print(f"  {'PGA [g]':>7} {'deriva máx [%]':>14} {'piso crítico':>12} {'u techo [mm]':>12} {'V_b máx [kN]':>12}  estado")
    for step in data["steps"]:
        s = step["summary"]
        d = s["max_drift"]
        estado = "colapso numérico (> 4 %)" if d > 0.04 else "daño (> 2,5 %)" if d > 0.025 else "sin servicio (> 1 %)" if d > 0.01 else "servicio"
        print(f"  {step['pga']:7.2f} {d * 100:14.2f} {s['critical_story_drift']:12d} {s['max_displacement'] * 1e3:12.1f} {s['max_base_shear'] / 1e3:12.0f}  {estado}")
    slope = data["drift_array"][0] / data["pga_array"][0]
    print(f"\nPendiente deriva/PGA = {slope * 100:.3f} % por g (modelo lineal: constante); PGA de colapso numérico ≈ {0.04 / slope:.2f} g por extrapolación.")
    summ = run_ida(ShearBuildingInput(N, M, K, 0.05), ag, dt, PGAS, parallel=False)
    print(f"services.run_ida (serial): {len(summ.pga_steps)} niveles evaluados, derivas {np.round(np.array(summ.drift_max) * 100, 2).tolist()} %, colapsados {summ.collapsed}")
    print("Hasta la 5.6.1 los llamadores sin alturas explícitas (run_parallel, MultiRecordIDA, services.run_ida) dividían por 3000 «mm» y la deriva salía mil veces menor: ahora el defecto es 3,0 m.")


if __name__ == "__main__":
    main()
