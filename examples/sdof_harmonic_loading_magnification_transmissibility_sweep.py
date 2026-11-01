"""Carga armónica: factor de amplificación dinámica, transmisibilidad y comprobación del régimen permanente por Newmark (Chopra cap. 3).

Barrido de frecuencias γ = Ω/ω_n para ξ = 2, 5, 10 y 20 %:
    H_u = 1/√((1 − γ²)² + (2ξγ)²)      H_a = γ²·H_u      TR = √(1 + (2ξγ)²)·H_u
En resonancia H_u = 1/(2ξ); en γ = √2 la transmisibilidad vale 1 para cualquier ξ (el
aislamiento de vibraciones empieza por encima). Después se integra un oscilador de 1 000 kg y
400 kN/m (ω_n = 20 rad/s, ξ = 5 %) bajo F = 1 kN·sin(0,9·ω_n·t) y se compara la amplitud
estacionaria de Newmark con (F₀/k)·H_u(0,9) = 2,5 mm × 4,757.

Ejecutar:  python examples/sdof_harmonic_loading_magnification_transmissibility_sweep.py
"""
import numpy as np

from seismodyn import DirectSolver, FrequencySweep, SDOFSystem


def main() -> None:
    gammas = np.array([0.5, 0.9, 1.0, 1.1, np.sqrt(2.0), 2.0, 3.0])
    print(f"  {'ξ':>5} " + " ".join(f"{'H_u(' + f'{g:.2f}' + ')':>11}" for g in gammas) + f" {'1/(2ξ)':>8}")
    for xi in (0.02, 0.05, 0.10, 0.20):
        H = FrequencySweep.displacement_factor(gammas, xi)
        print(f"  {xi:5.2f} " + " ".join(f"{h:11.3f}" for h in H) + f" {FrequencySweep.resonance_amplification(xi):8.2f}")
    print(f"\n  {'ξ':>5} " + " ".join(f"{'TR(' + f'{g:.2f}' + ')':>11}" for g in gammas))
    for xi in (0.02, 0.05, 0.10, 0.20):
        TR = FrequencySweep.transmissibility(gammas, xi)
        print(f"  {xi:5.2f} " + " ".join(f"{v:11.3f}" for v in TR))
    print("TR = 1 exactamente en γ = √2 para todo ξ: por encima el soporte recibe menos fuerza que la aplicada (aislamiento).\n")

    sdof = SDOFSystem(mass=1000.0, stiffness=4.0e5, damping_ratio=0.05)
    F0, Omega = 1000.0, 0.9 * sdof.omega_n
    t = np.arange(0.0, 40.0, 0.005)
    u, _, _ = DirectSolver.newmark_beta(sdof, t, F0 * np.sin(Omega * t))
    u_ss = np.max(np.abs(u[t > 30.0]))
    H = FrequencySweep.displacement_factor(0.9, 0.05)
    print(f"Oscilador m = 1 000 kg, k = 400 kN/m, ξ = 5 %, Ω = 0,9·ω_n: amplitud estacionaria Newmark = {u_ss * 1e3:.3f} mm; "
          f"(F₀/k)·H_u = {F0 / sdof.stiffness * 1e3:.2f} mm × {float(H):.3f} = {F0 / sdof.stiffness * H * 1e3:.3f} mm "
          f"(diferencia {abs(u_ss / (F0 / sdof.stiffness * H) - 1) * 100:.2f} %)")
    print(f"Ángulo de fase φ = atan(2ξγ/(1 − γ²)) = {np.degrees(np.arctan2(2 * 0.05 * 0.9, 1 - 0.81)):.1f}°; en resonancia sería 90°.")


if __name__ == "__main__":
    main()
