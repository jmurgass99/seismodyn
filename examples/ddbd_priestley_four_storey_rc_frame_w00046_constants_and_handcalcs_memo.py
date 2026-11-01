"""Diseño directo por desplazamientos (Priestley, Calvi y Kowalsky 2007) de un pórtico de hormigón de 4 pisos y la memoria handcalcs.

Masas 117,6/116,7/116,7/102,4 t a 3,5/6,5/9,5/12,5 m; deriva objetivo 1,5 %, ductilidad μ = 3,
espectro de desplazamiento EC8 (a_g = 0,30 g, T_C = 0,6, T_D = 2,0) reducido por
η = √(10/(5 + ξ)). Pasos: perfil Δ_i, SDOF equivalente (Δ_d, M_e, H_e), ξ_eq de Priestley
Ec. 3.17a, T_e del espectro reducido, K_e = 4π²M_e/T_e² y V_b = K_e·Δ_d con reparto F_i.
Constantes de la ficha W00046: con μ = 1,147, ξ_eq = 0,073 y η = 0,902. La memoria
`ddbd_4story_memo` genera el LaTeX paso a paso con handcalcs.

Ejecutar:  python examples/ddbd_priestley_four_storey_rc_frame_w00046_constants_and_handcalcs_memo.py
"""
import numpy as np

from seismodyn import DDBDInput, design_ddbd
from seismodyn.services.ddbd import _eta_damping, _xi_eq_frame

MASSES = (117.6e3, 116.7e3, 116.7e3, 102.4e3)
HEIGHTS = (3.5, 6.5, 9.5, 12.5)


def main() -> None:
    res = design_ddbd(DDBDInput(n_stories=4, masses=MASSES, heights=HEIGHTS, target_drift=0.015, mu_target=3.0))
    print("Pórtico RC 4 pisos, deriva 1,5 %, μ = 3, espectro EC8 a_g = 0,30 g:")
    for n in res.notes:
        print("  ", n)
    print(f"\n  {'piso':>4} {'z [m]':>5} {'m [t]':>6} {'Δ_i [mm]':>8} {'F_i [kN]':>8} {'V_i [kN]':>8}")
    V = np.cumsum(res.Fi[::-1])[::-1]
    for i in range(4):
        print(f"  {i + 1:4d} {HEIGHTS[i]:5.1f} {MASSES[i] / 1e3:6.1f} {res.delta_profile[i] * 1e3:8.1f} {res.Fi[i] / 1e3:8.1f} {V[i] / 1e3:8.1f}")
    print(f"  Σ F_i = {sum(res.Fi) / 1e3:.1f} kN = V_b; M_e/M_total = {res.Me / sum(MASSES):.3f}; H_e/H = {res.He / HEIGHTS[-1]:.3f}")
    xi_w, eta_w = _xi_eq_frame(1.147), _eta_damping(_xi_eq_frame(1.147))
    print(f"\nFicha W00046 (μ = 1,147): ξ_eq = 0,05 + 0,565·(μ − 1)/(μ·π) = {xi_w:.4f} (ficha 0,073); η = √(10/(5 + 100·ξ)) = {eta_w:.4f} (ficha 0,902)")
    try:
        from seismodyn import ddbd_4story_memo
        latex, memo = ddbd_4story_memo(MASSES, tuple(d * 1e3 for d in res.delta_profile), HEIGHTS, 3.0, res.Te)
        print(f"\nMemoria handcalcs: Δ_d = {memo.delta_d_mm:.1f} mm, M_e = {memo.Me_t:.1f} t, H_e = {memo.He_m:.2f} m, ξ_eq = {memo.xi_eq_pct:.1f} %, K_e = {memo.Ke_MN_per_m:.2f} MN/m, V_b = {memo.Vb_kN:.1f} kN; "
              f"LaTeX de {len(latex)} caracteres ({latex.count(chr(92) + 'begin')} bloques)")
        print("  Primera línea del LaTeX:", latex.strip().splitlines()[0][:90])
    except Exception as exc:  # noqa: BLE001
        print(f"\nMemoria handcalcs no disponible aquí ({type(exc).__name__}): instala el extra `memos`.")
    res2 = design_ddbd(DDBDInput(n_stories=4, masses=MASSES, heights=HEIGHTS, target_drift=0.02, mu_target=3.0))
    print(f"\nCon deriva 2 % la demanda Δ_d = {res2.delta_d * 1e3:.0f} mm supera la meseta de desplazamiento del espectro de a_g = 0,30 g ({max(res2.notes, key=len)[:60]}…): "
          "el paquete lo avisa y T_e queda en el borde; hace falta más a_g o menos deriva, no un pórtico más flexible.")
    print("DDBD parte del desplazamiento admisible y deriva la resistencia; el método basado en fuerzas hace lo contrario y suele dar periodos elásticos que no se corresponden con la respuesta agrietada.")


if __name__ == "__main__":
    main()
