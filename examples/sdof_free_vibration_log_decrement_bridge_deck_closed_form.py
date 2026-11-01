"""Vibración libre de un tablero de puente: solución cerrada, Newmark y decremento logarítmico (Chopra cap. 2, UPC Ej. 4).

Tablero de 1 000 t con T = 2,0 s y ξ = 2 % (k = (2π/T)²·m = 9,87 MN/m) soltado desde 5 mm.
Se compara la solución cerrada u(t) = e^(−ξω_n t)·[u₀ cos ω_d t + (ξω_n u₀/ω_d) sin ω_d t] con
Newmark de aceleración promedio (dt = T/200), se mide el decremento logarítmico sobre los
picos, δ = ln(u_i/u_(i+1)), y se recupera ξ = δ/√(4π² + δ²). Después, el Ejercicio 4 de la
UPC: un puente cuya amplitud cae de 5 a 1 mm en 20 ciclos de 3 s → T = 0,15 s, ξ = 1,28 %.

Ejecutar:  python examples/sdof_free_vibration_log_decrement_bridge_deck_closed_form.py
"""
import numpy as np

from seismodyn import DirectSolver, DynamicsBenchmarks, SDOFSystem

M, T, XI, U0 = 1.0e6, 2.0, 0.02, 0.005


def main() -> None:
    k = (2 * np.pi / T) ** 2 * M
    sdof = SDOFSystem(mass=M, stiffness=k, damping_ratio=XI)
    print(f"Tablero: m = {M / 1e3:.0f} t, k = {k / 1e6:.3f} MN/m → T_n = {sdof.period_n:.3f} s, f_n = {sdof.frequency_n:.3f} Hz, "
          f"ω_n = {sdof.omega_n:.4f} rad/s, T_d = {sdof.period_d:.4f} s")
    t = np.arange(0.0, 20.0 + 1e-9, T / 200)
    u_exact = sdof.free_vibration(t, u0=U0)
    u_num, _, _ = DirectSolver.newmark_beta(sdof, t, np.zeros_like(t), u0=U0)
    print(f"Newmark (dt = T/200) frente a la cerrada: error máximo {np.max(np.abs(u_num - u_exact)) / U0 * 100:.3f} % de u₀\n")

    peaks = [i for i in range(1, len(t) - 1) if u_exact[i] > u_exact[i - 1] and u_exact[i] > u_exact[i + 1]]
    print(f"  {'pico':>4} {'t [s]':>7} {'u [mm]':>7} {'δ = ln(u_i/u_i+1)':>18} {'ξ estimado':>10}")
    for n, i in enumerate(peaks[:6]):
        if n < len(peaks) - 1:
            d = np.log(u_exact[i] / u_exact[peaks[n + 1]])
            xi_est = d / np.sqrt(4 * np.pi ** 2 + d ** 2)
            print(f"  {n + 1:4d} {t[i]:7.3f} {u_exact[i] * 1e3:7.3f} {d:18.5f} {xi_est:10.5f}")
    delta_teo = 2 * np.pi * XI / np.sqrt(1 - XI ** 2)
    print(f"δ teórico = 2πξ/√(1−ξ²) = {delta_teo:.5f}; tras 10 ciclos la amplitud es e^(−10δ) = {np.exp(-10 * delta_teo):.3f} veces u₀")

    xi_upc = DynamicsBenchmarks.bridge_log_decrement(5e-3, 1e-3, 20)
    print(f"\nUPC Ej. 4: 5 mm → 1 mm en 20 ciclos de 3 s: T = {3.0 / 20:.2f} s, ξ = {xi_upc:.4f} (guía: 0,0128)")


if __name__ == "__main__":
    main()
