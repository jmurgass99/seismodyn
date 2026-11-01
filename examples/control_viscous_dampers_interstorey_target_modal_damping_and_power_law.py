"""Amortiguadores viscosos entre pisos: coeficiente c para un amortiguamiento modal objetivo, verificación modal y reducción de respuesta; amortiguador no lineal de ley de potencia.

Edificio cortante de 5 pisos (20 t, 25 MN/m, ξ = 2 %). Se reparten dampers lineales entre pisos
consecutivos con `ViscousDamper.optimal_for_mode` (energía de deformación: ξ_añadido =
c·(φ_i − φ_j)²/(2ω₁)) para sumar un 15 % en el modo 1, se comprueba el ξ₁ resultante con
φᵀCφ/(2ω₁) y se integra El Centro con y sin dampers. Después, el damper de fluido no lineal
F = C·sign(v)·|v|^α con α = 0,5: su amortiguamiento equivalente depende de la amplitud
(`equivalent_damping_ratio`), lo que lo hace más eficaz a velocidades bajas.

Ejecutar:  python examples/control_viscous_dampers_interstorey_target_modal_damping_and_power_law.py
"""
from pathlib import Path

import numpy as np

from seismodyn import BuildingGenerator, DirectSolver, DynamicResults, ViscousDamper
from seismodyn.analysis.dampers import equivalent_damping_ratio
from seismodyn.analysis.transient_csv import parse_accelerogram

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
N, M_F, K_F, XI = 5, 20_000.0, 25.0e6, 0.02
TARGET = 0.15


def main() -> None:
    ag, t = REC.a_g * 9.81, REC.t
    b = BuildingGenerator.create_shear_building(N, M_F, K_F, damping_ratio=XI)
    modal = b.compute_modal_properties()
    phi1, om1 = modal["phi"][:, 0], modal["omegas"][0]
    F = (-b.mass_matrix @ np.outer(ag, np.ones(N)).T).T
    u0, v0, a0 = DirectSolver.solve_mdof_newmark(b, t, F)
    r0 = DynamicResults(t, u0, v0, a0, b).get_max_summary(np.full(N, 3.0))

    bd = BuildingGenerator.create_shear_building(N, M_F, K_F, damping_ratio=XI)
    print(f"Edificio {N} pisos, T₁ = {modal['periods'][0]:.3f} s, ξ₁ = {XI:.2f}; objetivo +{TARGET:.0%} en el modo 1 con un damper por entrepiso\n")
    print(f"  {'entrepiso':>9} {'φ_i − φ_j':>9} {'c [kN·s/m]':>10}")
    for i in range(N):
        dof_j = None if i == 0 else i - 1
        d = ViscousDamper.optimal_for_mode(bd, mode_n=1, target_damping=TARGET / N, dof_i=i, dof_j=dof_j)
        d.add_to(bd)
        dphi = phi1[i] - (phi1[dof_j] if dof_j is not None else 0.0)
        print(f"  {('suelo-1' if i == 0 else f'{i}-{i + 1}'):>9} {dphi:9.4f} {d.c / 1e3:10.1f}")
    zeta1 = phi1 @ bd.damping_matrix @ phi1 / (2 * om1)
    print(f"ξ₁ resultante = φ₁ᵀCφ₁/(2ω₁) = {zeta1:.3f} (= {XI:.2f} + {TARGET:.2f}); los dampers del entrepiso bajo, donde φ_i − φ_j es mayor, necesitan menos c.\n")
    u1, v1, a1 = DirectSolver.solve_mdof_newmark(bd, t, F)
    r1 = DynamicResults(t, u1, v1, a1, bd).get_max_summary(np.full(N, 3.0))
    print(f"  {'magnitud':26} {'ξ = 2 %':>9} {'con dampers':>11} {'razón':>6}")
    for name, k, f in (("u cubierta máx [mm]", "max_displacement", 1e3), ("deriva máx [%]", "max_drift", 100), ("cortante basal [kN]", "max_base_shear", 1e-3)):
        print(f"  {name:26} {r0[k] * f:9.1f} {r1[k] * f:11.1f} {r1[k] / r0[k]:6.2f}")
    print("\nDamper no lineal F = C·sign(v)·|v|^0,5 sobre el SDOF del modo 1 (m_eff, ω₁): ξ_eq según la amplitud u₀")
    m_eff = modal["meff"][0]
    C_lin = 2 * 0.15 * m_eff * om1
    print(f"  lineal equivalente para ξ = 0,15: C = 2ξmω = {C_lin / 1e3:.0f} kN·s/m")
    for u0_mm in (10, 25, 50, 100):
        C_nl = C_lin * (om1 * 0.025) ** 0.5          # misma fuerza que el lineal a v = ω·25 mm
        print(f"  u₀ = {u0_mm:3d} mm: ξ_eq(α = 0,5) = {equivalent_damping_ratio(C_nl, 0.5, m_eff, om1, u0_mm / 1e3):.3f}")
    print("El damper de ley de potencia da más amortiguamiento a amplitudes pequeñas y limita la fuerza máxima a grandes velocidades; el lineal mantiene ξ constante.")


if __name__ == "__main__":
    main()
