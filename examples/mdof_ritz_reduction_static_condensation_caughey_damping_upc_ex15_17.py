"""Reducción de Ritz, condensación estática de Guyan y amortiguamiento de Caughey (UPC Ej. 15 y 17, Chopra caps. 11 y 14).

- Ej. 15: edificio de 2 pisos (150/100 t; 60/−30/30 MN/m): ω = 10,0 y 24,5 rad/s exactos;
  con un vector de Ritz lineal [1, 2] el cociente de Rayleigh da 10,4 rad/s (cota superior).
- Ej. 17: 3 pisos (200/150/100 t): Ritz lineal 5,9 rad/s; con lineal + cuadrático 5,9 y 12,8.
- Guyan: K = [[3000, −1000], [−1000, 1000]] condensando el GDL 2 → K_red = 3000 − 1000²/1000 = 2000.
- Caughey: C = M·Σ a_j·(M⁻¹K)^j asigna exactamente ξ = 5, 5 y 8 % a los tres modos del Ej. 17,
  frente a Rayleigh (dos términos) que solo fija dos.

Ejecutar:  python examples/mdof_ritz_reduction_static_condensation_caughey_damping_upc_ex15_17.py
"""
import numpy as np

from seismodyn import CaugheyDamping, MDOFSystem, RitzRayleighReduction, StaticCondensation


def main() -> None:
    s15 = MDOFSystem(mass_matrix=np.diag([150e3, 100e3]), stiffness_matrix=np.array([[60e6, -30e6], [-30e6, 30e6]]))
    om, _ = s15.perform_modal_analysis()
    om_r, _, _ = RitzRayleighReduction(s15, [RitzRayleighReduction.linear_height(2)]).solve()
    print(f"Ej. 15: exactos ω = {om[0]:.3f}, {om[1]:.3f} rad/s (guía 10,0 y 24,5); Ritz lineal ω₁ = {om_r[0]:.3f} rad/s (guía 10,4) → cota superior {(om_r[0] / om[0] - 1) * 100:+.1f} %")

    s17 = MDOFSystem(mass_matrix=np.diag([2e5, 1.5e5, 1e5]), stiffness_matrix=np.array([[5e7, -2e7, 0], [-2e7, 3e7, -1e7], [0, -1e7, 1e7]]))
    om17, phi17 = s17.perform_modal_analysis()
    r1, _, _ = RitzRayleighReduction(s17, [RitzRayleighReduction.linear_height(3)]).solve()
    r2, _, _ = RitzRayleighReduction(s17, [RitzRayleighReduction.linear_height(3), RitzRayleighReduction.quadratic_height(3)]).solve()
    print(f"Ej. 17: exactos ω = {np.round(om17, 3)} rad/s; Ritz lineal ω₁ = {r1[0]:.3f} (guía 5,9); lineal + cuadrático ω = {r2[0]:.3f}, {r2[1]:.3f} (guía 5,9 y 12,8)")
    print("Cada vector de Ritz añadido acota mejor un modo más; las frecuencias de Ritz nunca quedan por debajo de las exactas.\n")

    K = np.array([[3000.0, -1000.0], [-1000.0, 1000.0]])
    M = np.diag([10.0, 0.0])
    M_red, K_red, T = StaticCondensation.reduce(M, K, master_dofs=[0])
    print(f"Guyan: K_red = {K_red[0, 0]:.1f} (cerrada 3000 − 1000·1000/1000 = 2000); T = {np.round(T.ravel(), 3)} (el GDL esclavo sigue al maestro ×{T[1, 0]:.1f})\n")

    zetas = [0.05, 0.05, 0.08]
    C = CaugheyDamping.build(s17.mass_matrix, s17.stiffness_matrix, modes=[0, 1, 2], omegas=om17, zetas=zetas)
    s17.compute_rayleigh_damping(0.05, 0.05, om17[0], om17[1])
    print(f"  {'modo':>4} {'ω [rad/s]':>9} {'ξ objetivo':>10} {'ξ Caughey':>9} {'ξ Rayleigh':>10}")
    for n in range(3):
        zc = phi17[:, n] @ C @ phi17[:, n] / (2 * om17[n])
        zr = phi17[:, n] @ s17.damping_matrix @ phi17[:, n] / (2 * om17[n])
        print(f"  {n + 1:4d} {om17[n]:9.3f} {zetas[n]:10.3f} {zc:9.4f} {zr:10.4f}")
    print("Caughey con tres términos clava los tres amortiguamientos; Rayleigh fija los dos primeros y el tercero sale el que sale.")


if __name__ == "__main__":
    main()
