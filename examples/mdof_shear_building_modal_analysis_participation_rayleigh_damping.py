"""Edificio cortante de 5 pisos: periodos, formas modales, participación, masa efectiva y amortiguamiento de Rayleigh por modo.

Cinco pisos de 20 t y 25 MN/m cada uno (pórtico de hormigón regular). `BuildingGenerator`
monta M y K, resuelve K·φ = ω²·M·φ y ajusta Rayleigh C = a₀·M + a₁·K para ξ = 5 % en los
modos 1 y 2. Se comprueba que Σ masa efectiva = 100 %, que el primer modo acumula el grueso
y se muestra el precio de Rayleigh: los modos 3 a 5 quedan sobreamortiguados
(ξ_n = a₀/(2ω_n) + a₁·ω_n/2).

Ejecutar:  python examples/mdof_shear_building_modal_analysis_participation_rayleigh_damping.py
"""
import numpy as np

from seismodyn import BuildingGenerator

N, M_FLOOR, K_FLOOR, XI = 5, 20_000.0, 25.0e6, 0.05


def main() -> None:
    b = BuildingGenerator.create_shear_building(N, M_FLOOR, K_FLOOR, damping_ratio=XI)
    modal = b.compute_modal_properties()
    om, phi = modal["omegas"], modal["phi"]
    print(f"Edificio cortante: {N} pisos × {M_FLOOR / 1e3:.0f} t, k = {K_FLOOR / 1e6:.0f} MN/m por piso\n")
    print(f"  {'modo':>4} {'T [s]':>7} {'f [Hz]':>7} {'Γ':>8} {'M_eff [%]':>9} {'Σ M_eff [%]':>11} {'ξ_n Rayleigh':>12}")
    acum = 0.0
    for n in range(N):
        acum += modal["meff_percentage"][n]
        zeta_n = phi[:, n] @ b.damping_matrix @ phi[:, n] / (2 * om[n])
        print(f"  {n + 1:4d} {modal['periods'][n]:7.3f} {om[n] / (2 * np.pi):7.3f} {modal['gammas'][n]:8.2f} {modal['meff_percentage'][n]:9.2f} {acum:11.2f} {zeta_n:12.4f}")
    print(f"\nFormas modales (normalizadas a techo = 1), filas = piso 1…{N}:")
    norm = phi / phi[-1, :]
    for i in range(N):
        print(f"  piso {i + 1}: " + " ".join(f"{norm[i, n]:8.3f}" for n in range(N)))
    a1 = 2 * XI / (om[0] + om[1])
    a0 = a1 * om[0] * om[1]
    print(f"\nRayleigh ajustado a ξ = {XI:.2f} en modos 1 y 2: a₀ = {a0:.4f} s⁻¹, a₁ = {a1:.5f} s → ξ_3…ξ_5 = {', '.join(f'{phi[:, n] @ b.damping_matrix @ phi[:, n] / (2 * om[n]):.3f}' for n in range(2, N))}.")
    print("Los modos altos quedan sobreamortiguados; si importan (espectros de piso, equipos), usar Caughey con más términos (ver el caso de condensación y Caughey).")


if __name__ == "__main__":
    main()
