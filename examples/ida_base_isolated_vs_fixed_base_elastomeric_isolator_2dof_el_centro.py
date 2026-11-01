"""Aislamiento de base frente a base fija bajo El Centro escalado: IDA de un sistema de 2 GDL con aislador elastomérico lineal-equivalente.

Superestructura de 204 t (W = 2 MN) con T_fijo = 0,5 s y ξ = 5 % sobre un aislador LRB
(G = 0,4 MPa, Ø 0,8 m, 200 mm de goma, Q_d = 5 % W, K_u/K_d = 10) calibrado a T_eff = 2,5 s con
desplazamiento de diseño D_d = 250 mm. `ElastomericIsolator.bilinear_for` da K_initial, K_eff,
Q_d, D_y y el amortiguamiento efectivo β_eff = (2/π)·Q_d·(D_d − D_y)/(K_eff·D_d²) (AASHTO).
`run_ida_isolated` monta el 2 GDL (base + superestructura) y `run_ida_fixed_base` el SDOF
equivalente; se comparan deriva y aceleración de la superestructura y el desplazamiento del
aislador para PGA de 0,1 a 0,7 g.

Ejecutar:  python examples/ida_base_isolated_vs_fixed_base_elastomeric_isolator_2dof_el_centro.py
"""
from pathlib import Path

import numpy as np

from seismodyn.analysis.ida_isolated import run_ida_fixed_base, run_ida_isolated
from seismodyn.analysis.transient_csv import parse_accelerogram
from seismodyn.systems.isolators import GRAVITY, ElastomericIsolator

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
W, T_FIX, T_ISO, D_D = 2.0e6, 0.5, 2.5, 0.25
PGAS = [0.1, 0.2, 0.3, 0.5, 0.7]


def main() -> None:
    ag, dt = REC.a_g * 9.81, REC.dt
    m = W / GRAVITY
    k = (2 * np.pi / T_FIX) ** 2 * m
    iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
    p = iso.bilinear_for(W, T_ISO, D_D)
    print(f"Aislador: K_H del caucho = G·A/T_r = {iso.geometry.horizontal_stiffness / 1e6:.3f} MN/m = K_post; K_initial = {p.K_initial / 1e6:.2f} MN/m; K_eff(T = {T_ISO} s) = {p.K_eff / 1e6:.3f} MN/m; "
          f"Q_d = {p.Q_d / 1e3:.0f} kN; D_y = Q_d/(K_i − K_post) = {p.Q_d / (p.K_initial - iso.geometry.horizontal_stiffness) * 1e3:.1f} mm; β_eff(D_d = {D_D * 1e3:.0f} mm) = {p.damping_eff:.3f}")
    print(f"Superestructura: m = {m / 1e3:.1f} t, k = {k / 1e6:.2f} MN/m, T_fijo = {T_FIX} s\n")
    fixed = run_ida_fixed_base(m, k, 0.05, ag, dt, PGAS, story_height=3.0)
    isol = run_ida_isolated(m, k, 0.05, iso, W, T_ISO, ag, dt, PGAS, design_displacement=D_D, story_height=3.0)
    print(f"  {'PGA [g]':>7} {'deriva fija [%]':>15} {'deriva aislada [%]':>18} {'razón':>6} {'a fija [g]':>10} {'a aislada [g]':>13} {'u aislador [mm]':>15} {'D_d':>5}")
    for i, pga in enumerate(isol["im_array"]):
        j = list(fixed["im_array"]).index(pga) if pga in fixed["im_array"] else None
        df = fixed["drift_super"][j] if j is not None else float("nan")
        af = fixed["accel_super"][j] if j is not None else float("nan")
        print(f"  {pga:7.2f} {df * 100:15.3f} {isol['drift_super'][i] * 100:18.3f} {isol['drift_super'][i] / df:6.2f} {af / 9.81:10.3f} {isol['accel_super'][i] / 9.81:13.3f} {isol['disp_iso'][i] * 1e3:15.0f} {'>' if isol['disp_iso'][i] > D_D else 'ok':>5}")
    print(f"\nColapso: fija {fixed['collapsed']}, aislada {isol['collapsed']}. El aislador recorta la deriva y la aceleración de la superestructura a una fracción, a cambio de desplazamientos del aislador que en 0,7 g superan el D_d de 250 mm: habría que recalibrar β_eff y la junta sísmica.")
    print("El modelo lineal-equivalente (K_eff, β_eff) es el de anteproyecto de AASHTO/ASCE 7 cap. 17; el Bouc-Wen del LRB está en el caso de control de aislamiento.")


if __name__ == "__main__":
    main()
