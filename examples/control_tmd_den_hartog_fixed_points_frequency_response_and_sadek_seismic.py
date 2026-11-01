"""Amortiguador de masa sintonizada: óptimo de Den Hartog, respuesta en frecuencia con y sin TMD y la variante sísmica de Sadek.

Sistema principal de 100 t y f = 1,0 Hz con ξ_s = 2 % (pasarela o chimenea esbelta). Con μ = 3 %
Den Hartog da f_opt = 1/(1 + μ) y ξ_opt = √(3μ/(8(1 + μ)³)); la curva de amplificación con TMD
tiene dos picos iguales (puntos fijos) muy por debajo del 1/(2ξ_s) = 25 del sistema solo.
Se tabula la reducción para μ = 1…5 % y se compara con los óptimos de Sadek et al. (1997)
para excitación sísmica, que sintonizan algo más bajo y amortiguan más.

Ejecutar:  python examples/control_tmd_den_hartog_fixed_points_frequency_response_and_sadek_seismic.py
"""
import numpy as np

from seismodyn import TunedMassDamper
from seismodyn.systems.tmd import TMDInput, design_tmd

M, F_N, XI_S = 1.0e5, 1.0, 0.02
K = M * (2 * np.pi * F_N) ** 2


def main() -> None:
    gam = np.linspace(0.7, 1.3, 1201)
    print(f"Sistema principal: m = {M / 1e3:.0f} t, f = {F_N} Hz, ξ_s = {XI_S:.2f} → amplificación en resonancia sin TMD 1/(2ξ_s) = {1 / (2 * XI_S):.1f}\n")
    print(f"  {'μ':>5} {'f_opt':>6} {'ξ_opt':>6} {'m_t [kg]':>8} {'k_t [kN/m]':>10} {'c_t [kN·s/m]':>12} {'DAF máx con TMD':>15} {'reducción':>9} {'picos en γ':>14}")
    for mu in (0.01, 0.02, 0.03, 0.05):
        tmd = TunedMassDamper(M, K, XI_S, mass_ratio=mu)
        daf = tmd.dynamic_magnification_with_tmd(gam)
        peaks = [gam[i] for i in range(1, len(gam) - 1) if daf[i] > daf[i - 1] and daf[i] > daf[i + 1]]
        print(f"  {mu:5.2f} {tmd.f_opt:6.4f} {tmd.zeta_opt:6.4f} {tmd.m_t:8.0f} {tmd.k_t / 1e3:10.1f} {tmd.c_t / 1e3:12.2f} {daf.max():15.2f} {daf.max() / (1 / (2 * XI_S)):9.3f} {', '.join(f'{p:.3f}' for p in peaks):>14}")
    tmd = TunedMassDamper(M, K, XI_S, mass_ratio=0.03)
    sys2 = tmd.to_mdof_system()
    om, _ = sys2.perform_modal_analysis()
    resumen = {k: round(float(v), 4) for k, v in tmd.summary().items()}
    print(f"\nμ = 3 %: sistema de 2 GDL con frecuencias {om[0] / (2 * np.pi):.3f} y {om[1] / (2 * np.pi):.3f} Hz (se abren alrededor de 1 Hz); resumen: {resumen}")
    print(f"\n  {'μ':>5} {'Den Hartog f_opt':>16} {'ξ_opt':>6} {'Sadek f_opt':>11} {'ξ_opt':>6}")
    for mu in (0.01, 0.02, 0.03, 0.05):
        h = design_tmd(TMDInput(M, K, mu, "harmonic"))
        s = design_tmd(TMDInput(M, K, mu, "seismic"))
        print(f"  {mu:5.2f} {h.f_TMD_Hz / F_N:16.4f} {h.xi_TMD_optimal:6.4f} {s.f_TMD_Hz / F_N:11.4f} {s.xi_TMD_optimal:6.4f}")
    print("\nCon μ = 3 % el pico baja de 25 a ~6 (reducción al 24 %); Sadek sintoniza más bajo y amortigua el doble porque la excitación sísmica es de banda ancha, no armónica.")


if __name__ == "__main__":
    main()
