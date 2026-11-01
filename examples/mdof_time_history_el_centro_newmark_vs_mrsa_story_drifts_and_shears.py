"""Historia temporal MDOF con Newmark bajo El Centro frente al análisis modal espectral con el espectro del mismo registro.

Edificio de 3 pisos (200/150/100 t, 30/20/10 MN/m, 3 m por piso, ξ = 5 % Rayleigh) bajo
El Centro escalado a PGA 0,25 g. `DirectSolver.solve_mdof_newmark` integra F = −M·1·a_g(t);
`DynamicResults` saca derivas (alturas en m) y cortantes de piso. Después se calcula el
espectro de respuesta del propio registro (ZOH, ξ = 5 %) y se hace MRSA con él: las
combinaciones SRSS/CQC de máximos modales deben quedar cerca de los máximos de la historia
temporal (no coinciden porque los máximos modales no ocurren a la vez).

Ejecutar:  python examples/mdof_time_history_el_centro_newmark_vs_mrsa_story_drifts_and_shears.py
"""
from pathlib import Path

import numpy as np

from seismodyn import BuildingGenerator, DirectSolver, DynamicResults, ModalResponseSpectrumAnalysis
from seismodyn.analysis.transient_csv import parse_accelerogram
from seismodyn.solvers.zoh import zoh_response_spectrum

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
MASSES, STIFFS, H = np.array([2e5, 1.5e5, 1e5]), np.array([3e7, 2e7, 1e7]), np.full(3, 3.0)
PGA_G = 0.25


def main() -> None:
    ag = REC.a_g * 9.81 * (PGA_G / REC.pga_g)
    t = REC.t
    b = BuildingGenerator.create_shear_building(3, MASSES, STIFFS, damping_ratio=0.05)
    F = (-b.mass_matrix @ np.outer(ag, np.ones(3)).T).T
    u, v, a = DirectSolver.solve_mdof_newmark(b, t, F)
    res = DynamicResults(t, u, v, a, b)
    s = res.get_max_summary(H)
    shears = res.story_shears()
    print(f"El Centro escalado a {PGA_G} g, {len(t)} pasos de {REC.dt} s; T₁ = {b.compute_modal_properties()['periods'][0]:.3f} s\n")
    print(f"  {'piso':>4} {'u_máx [mm]':>10} {'deriva máx [%]':>14} {'V_máx [kN]':>10}")
    for i in range(3):
        print(f"  {i + 1:4d} {np.max(np.abs(u[:, i])) * 1e3:10.1f} {s['max_drifts_per_floor'][i] * 100:14.3f} {np.max(np.abs(shears[:, i])) / 1e3:10.1f}")
    print(f"Deriva máxima {s['max_drift'] * 100:.3f} % en el piso {s['critical_story_drift']}; cortante basal máximo {s['max_base_shear'] / 1e3:.1f} kN en t = {t[np.argmax(np.abs(shears[:, 0]))]:.2f} s\n")

    periods = np.linspace(0.05, 3.0, 300)
    spec = zoh_response_spectrum(ag, REC.dt, periods, damping=0.05)
    sa = lambda T: float(np.interp(T, periods, spec["Sa"]))  # noqa: E731
    mrsa = ModalResponseSpectrumAnalysis(b, sa, damping=0.05, storey_heights=H)
    srss, cqc = mrsa.run("SRSS"), mrsa.run("CQC")
    print(f"  {'magnitud':26} {'historia temporal':>17} {'MRSA SRSS':>10} {'MRSA CQC':>9}")
    print(f"  {'u techo [mm]':26} {np.max(np.abs(u[:, 2])) * 1e3:17.1f} {srss['u_comb'][2] * 1e3:10.1f} {cqc['u_comb'][2] * 1e3:9.1f}")
    print(f"  {'cortante basal [kN]':26} {s['max_base_shear'] / 1e3:17.1f} {srss['base_shear'] / 1e3:10.1f} {cqc['base_shear'] / 1e3:9.1f}")
    print("\nEl MRSA con el espectro del registro reproduce los máximos de la historia temporal con el margen propio de combinar picos modales que no son simultáneos; "
          "con un espectro de diseño suavizado la comparación ya no tiene sentido registro a registro.")


if __name__ == "__main__":
    main()
