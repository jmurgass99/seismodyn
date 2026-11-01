"""Espectros de piso para equipos en cubierta por el método en cascada: aceleración absoluta del piso → espectro de respuesta del equipo.

Edificio cortante de 5 pisos (20 t, 25 MN/m, ξ = 5 %) bajo El Centro escalado a 0,30 g. Se integra
la historia (Newmark MDOF), se obtiene la aceleración absoluta de cada piso a_abs = a_rel + a_g y
`compute_floor_spectrum` calcula el espectro de respuesta de un equipo (ξ = 5 %) apoyado en
ese piso. La amplificación PFA/PGA crece con la altura y el espectro de piso se dispara en los
periodos propios del edificio: un equipo sintonizado con T₁ puede ver aceleraciones de 5 a
10 veces la del suelo. Se compara con la envolvente de ASCE 7-22 §13.3.1 (1 + 2·z/h → 3·PGA
en cubierta, con a_p entre 1 y 2,5 para el componente).

Ejecutar:  python examples/floor_response_spectra_equipment_on_roof_cascade_method_asce7_ch13.py
"""
from pathlib import Path

import numpy as np

from seismodyn import BuildingGenerator, DirectSolver
from seismodyn.analysis.floor_spectra import FloorSpectrumInput, compute_floor_spectrum
from seismodyn.analysis.transient_csv import parse_accelerogram
from seismodyn.solvers.zoh import zoh_response_spectrum

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
N, PGA_G = 5, 0.30
T_EQ = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5])


def main() -> None:
    ag = REC.a_g * 9.81 * (PGA_G / REC.pga_g)
    t, dt = REC.t, REC.dt
    b = BuildingGenerator.create_shear_building(N, 20_000.0, 25.0e6, damping_ratio=0.05)
    modal = b.compute_modal_properties()
    F = (-b.mass_matrix @ np.outer(ag, np.ones(N)).T).T
    u, v, a = DirectSolver.solve_mdof_newmark(b, t, F)
    print(f"Edificio {N} pisos: T₁ = {modal['periods'][0]:.3f} s, T₂ = {modal['periods'][1]:.3f} s; El Centro escalado a {PGA_G} g\n")
    Sa_g = zoh_response_spectrum(ag, dt, T_EQ, 0.05)["Sa"] / 9.81
    print(f"  {'nivel':>6} {'z/h':>5} {'PFA [g]':>7} {'PFA/PGA':>7} {'1+2z/h':>7} " + " ".join(f"{'Sa(' + str(T) + ')':>8}" for T in T_EQ))
    print(f"  {'suelo':>6} {0.0:5.2f} {PGA_G:7.3f} {1.0:7.2f} {1.0:7.2f} " + " ".join(f"{s:8.2f}" for s in Sa_g))
    for i in (0, 2, 4):
        a_abs = a[:, i] + ag
        r = compute_floor_spectrum(FloorSpectrumInput(a_abs, dt, T_EQ, damping_secondary=0.05))
        z_h = (i + 1) / N
        print(f"  {i + 1:6d} {z_h:5.2f} {r.PFA / 9.81:7.3f} {r.PFA / (PGA_G * 9.81):7.2f} {1 + 2 * z_h:7.2f} " + " ".join(f"{s / 9.81:8.2f}" for s in r.Sa))
    print(f"\nEn cubierta el espectro de piso en T ≈ T₁ = {modal['periods'][0]:.2f} s multiplica varias veces el espectro del suelo: es el caso de un tanque o un equipo flexible sintonizado con el edificio.")
    print("La envolvente 1 + 2·z/h de ASCE 7 §13.3.1 cubre la PFA, no el pico resonante del espectro de piso; para equipos sintonizados hay que usar el espectro de piso o el método alternativo de §13.3.1.4.")


if __name__ == "__main__":
    main()
