"""Método N2 (Fajfar, EC8 Anexo B): del pushover de un pórtico de 4 pisos al desplazamiento objetivo, con y sin corrección de periodo corto.

Pórtico de hormigón de 4 pisos (117,6/116,7/116,7/102,4 t; forma modal 0,25/0,5/0,75/1,0) y
espectro elástico EC8 tipo 1 suelo C con a_g = 0,30 g (T_C = 0,6 s). `analyze_pushover_n2` hace
la conversión MDOF → SDOF (Γ, m*), la bilinealización por igual energía (D_y*, F_y*, T*), lee
d_et* del espectro y aplica B.5 si T* < T_C. Dos curvas pushover:
- pórtico flexible: fluencia a 30 mm / 600 kN con rama plástica del 5 % hasta 180 mm → T* ≈ 1 s,
  periodo medio: d_t* = d_et* (igual desplazamiento);
- pórtico rígido: fluencia a 10 mm / 900 kN, elastoplástico hasta 60 mm → T* ≈ 0,35 s < T_C,
  q_u > 1: d_t* = (d_et*/q_u)·(1 + (q_u − 1)·T_C/T*) > d_et*.

Ejecutar:  python examples/pushover_n2_ec8_annex_b_four_storey_frame_target_displacement_and_short_period.py
"""
import numpy as np

from seismodyn import CapacityCurve, PushoverN2Input, analyze_pushover_n2
from seismodyn.analysis.pbsd import bilinearize_capacity
from seismodyn.seismology.codes_multi import design_spectrum

MASSES = (117.6e3, 116.7e3, 116.7e3, 102.4e3)
PHI = (0.25, 0.50, 0.75, 1.00)
T_GRID = np.linspace(0.02, 4.0, 800)
SA = design_spectrum("EU", 0.30, T_GRID, soil_class="C", R_or_q=1.0)
sa = lambda T: float(np.interp(T, T_GRID, SA))  # noqa: E731


def curve(dy_m: float, Vy_N: float, du_m: float, alpha: float) -> CapacityCurve:
    d = np.linspace(0.0, du_m, 40)
    F = np.where(d < dy_m, d * Vy_N / dy_m, Vy_N + (d - dy_m) * alpha * Vy_N / dy_m)
    return CapacityCurve(tuple(float(x) for x in d), tuple(float(x) for x in F))


def main() -> None:
    casos = (("pórtico flexible: fluencia a 30 mm / 600 kN, α = 5 %, d_u = 180 mm", curve(0.030, 600e3, 0.18, 0.05)),
             ("pórtico rígido: fluencia a 10 mm / 900 kN, elastoplástico, d_u = 60 mm", curve(0.010, 900e3, 0.06, 0.0)))
    for titulo, cc in casos:
        res = analyze_pushover_n2(PushoverN2Input(cc, PHI, MASSES, sa, Tc=0.6))
        s = res.sdof
        print(f"=== {titulo} ===")
        print(f"  Γ = {s.Gamma:.3f}, m* = {s.m_star / 1e3:.1f} t, D_y* = {s.Dy_star * 1e3:.1f} mm, F_y* = {s.Fy_star / 1e3:.0f} kN, T* = {s.T_star:.3f} s ({'corto' if res.is_short_period else 'medio/largo'}, T_C = 0,6 s)")
        print(f"  S_e(T*) = {sa(s.T_star) / 9.81:.3f} g → d_et* = {res.d_et_star * 1e3:.1f} mm; q_u = S_e·m*/F_y* = {res.q_u:.2f}; d_t* = {res.d_t_star * 1e3:.1f} mm ({res.d_t_star / res.d_et_star:.2f}·d_et*); d_t = Γ·d_t* = {res.d_t * 1e3:.1f} mm")
        print(f"  Capacidad {res.d_capacity * 1e3:.0f} mm → {'OK' if res.capacity_OK else 'INSUFICIENTE'}; ductilidad demandada en el SDOF μ = d_t*/D_y* = {res.d_t_star / s.Dy_star:.2f}\n")
    bl = bilinearize_capacity(np.linspace(0, 0.18, 40), casos[0][1].base_shears_N)
    print(f"Bilinealización por igual energía de la curva MDOF flexible: F_y = {bl.Fy / 1e3:.0f} kN, D_y = {bl.Dy * 1e3:.1f} mm, k_e = {bl.ke / 1e6:.1f} MN/m, μ disponible = D_u/D_y = {bl.mu:.1f}")
    print("En el pórtico rígido T* < T_C y q_u > 1: la regla de igual desplazamiento ya no vale y B.5 aumenta la demanda sobre la elástica; en el flexible d_t* = d_et*.")


if __name__ == "__main__":
    main()
