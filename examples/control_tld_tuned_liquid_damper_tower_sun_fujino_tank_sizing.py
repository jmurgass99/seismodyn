"""Amortiguador de líquido sintonizado para una torre de 0,3 Hz: profundidad de agua según Sun-Fujino para varias longitudes de tanque y el límite de aguas profundas.

Torre de telecomunicaciones de 500 t con f₁ = 0,30 Hz. Un TLD rectangular sintoniza el primer
modo de oleaje f = (1/2π)·√(g/L·tanh(πh/L)) a la frecuencia de la torre; `design_tld` resuelve
la profundidad h para L = 1,0 a 3,0 m con 2 % de la masa en agua y reparte la anchura. La
frecuencia tiene un techo en aguas profundas, f_máx = (1/2π)·√(g/L): con L = 3 m vale 0,288 Hz
< 0,30 y el tanque no se puede sintonizar; el paquete lo rechaza en vez de devolver un
tanque imposible (hasta 5.6.1 «saturaba» a h = 5·L y devolvía la frecuencia objetivo). El
amortiguamiento efectivo (0,05) es el típico con pantallas: el agua sola apenas disipa.

Ejecutar:  python examples/control_tld_tuned_liquid_damper_tower_sun_fujino_tank_sizing.py
"""
import numpy as np

from seismodyn.systems.tld import GRAVITY, TLDInput, design_tld
from seismodyn.systems.tmd import TMDInput, design_tmd

M_TOWER, F1, MU = 5.0e5, 0.30, 0.02


def main() -> None:
    print(f"Torre m = {M_TOWER / 1e3:.0f} t, f₁ = {F1} Hz; TLD con μ = {MU:.0%} → masa de agua {MU * M_TOWER / 1e3:.0f} t\n")
    print(f"  {'L [m]':>5} {'f_máx(L) [Hz]':>13} {'h [m]':>6} {'h/L':>5} {'f_TLD [Hz]':>10} {'anchura [m]':>11} {'ξ_eff':>5}")
    for L in (1.0, 1.5, 2.0, 2.5, 3.0):
        f_max = np.sqrt(GRAVITY / L) / (2 * np.pi)
        try:
            r = design_tld(TLDInput(f_target_Hz=F1, tank_length_m=L, mass_ratio=MU, M_main_kg=M_TOWER))
            width = r.liquid_mass_kg / (1000.0 * L * r.liquid_depth_m)
            print(f"  {L:5.1f} {f_max:13.3f} {r.liquid_depth_m:6.3f} {r.liquid_depth_m / L:5.2f} {r.f_TLD_Hz:10.4f} {width:11.1f} {r.damping_eff:5.2f}")
        except ValueError as exc:
            print(f"  {L:5.1f} {f_max:13.3f} {'—':>6} {'—':>5} {'no alcanzable':>10}  ({str(exc)[:70]}…)")
    k_tower = M_TOWER * (2 * np.pi * F1) ** 2
    tmd = design_tmd(TMDInput(M_TOWER, k_tower, MU, "harmonic"))
    print(f"\nTMD de la misma masa ({tmd.m_TMD_kg / 1e3:.0f} t): f_t = {tmd.f_TMD_Hz:.3f} Hz, k_t = {tmd.k_TMD_N_per_m / 1e3:.0f} kN/m, ξ_opt = {tmd.xi_TMD_optimal:.3f}")
    print("Cuanto más corto el tanque, menos profundo y más ancho: con L = 1 m bastan 12 cm de agua pero hacen falta 83 m de anchura total (varios tanques en paralelo).")
    print("La frecuencia del TLD no depende de la masa de agua (solo de L y h): sintonizar y disipar son decisiones separadas, la segunda la dan las pantallas.")


if __name__ == "__main__":
    main()
