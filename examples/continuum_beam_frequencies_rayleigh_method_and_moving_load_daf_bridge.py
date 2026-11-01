"""Vigas continuas: frecuencias cerradas de Euler-Bernoulli, método de Rayleigh (UPC Ej. 3) y carga móvil sobre un puente (UPC Ej. 9, Chopra cap. 17).

Puente losa de 30 m: EI = 1,5·10¹⁰ N·m², ρA = 10 000 kg/m. Frecuencias exactas
ω_n = (β_n L)²·√(EI/(ρA·L⁴)) con β_n L = nπ (biapoyada) y 1,8751, 4,6941… (voladizo).
Rayleigh con la parábola 4x(L−x)/L² da ω₁ = 10,95/L²·√(EI/ρA) frente al exacto π² = 9,87:
cota superior del 11 %; con la forma senoidal es exacto. Después un eje de 300 kN cruza el
puente a 20, 30 y 40 m/s: el factor de amplificación dinámica del centro de vano crece con la
velocidad adimensional α = v/(2·f₁·L).

Ejecutar:  python examples/continuum_beam_frequencies_rayleigh_method_and_moving_load_daf_bridge.py
"""
import numpy as np

from seismodyn import AxialBar, ContinuousBeam, MovingLoadOnBeam, RayleighMethod, ShapeFunctions

L, EI, RHO_A = 30.0, 1.5e10, 10_000.0


def main() -> None:
    ss = ContinuousBeam(L, EI, RHO_A, "simply_supported")
    cant = ContinuousBeam(L, EI, RHO_A, "cantilever")
    ff = ContinuousBeam(L, EI, RHO_A, "fixed_fixed")
    print(f"Viga L = {L:.0f} m, EI = {EI:.2e} N·m², ρA = {RHO_A:.0f} kg/m: frecuencias f_n [Hz] y β_n·L")
    print(f"  {'n':>2} {'biapoyada':>10} {'(β_nL)':>7} {'voladizo':>10} {'(β_nL)':>7} {'biempotrada':>11} {'(β_nL)':>7}")
    for n in (1, 2, 3):
        print(f"  {n:2d} {ss.frequency_n_hz(n):10.3f} {ss.beta_n_L(n):7.3f} {cant.frequency_n_hz(n):10.3f} {cant.beta_n_L(n):7.4f} {ff.frequency_n_hz(n):11.3f} {ff.beta_n_L(n):7.4f}")
    bar = AxialBar(L, EA=210e9 * 0.05, rho_A=7850 * 0.05, boundary="fixed_free")
    print(f"Barra axial empotrada-libre de 30 m (acero, 500 cm²): f₁ = {bar.omega_n(1) / (2 * np.pi):.1f} Hz = c/(4L) con c = √(E/ρ) = {np.sqrt(210e9 / 7850):.0f} m/s\n")

    exact = ss.omega_n(1)
    for nombre, (psi, d2) in (("parábola 4x(L−x)/L²", ShapeFunctions.simple_beam_parabola(L)), ("seno π x/L", ShapeFunctions.simple_beam_sine(L))):
        sd = RayleighMethod.equivalent_sdof(L, EI, RHO_A, psi, d2)
        print(f"Rayleigh con {nombre:22}: ω₁ = {sd.omega_n:.4f} rad/s = {sd.omega_n * L ** 2 / np.sqrt(EI / RHO_A):.3f}/L²·√(EI/ρA) (exacto π² = {np.pi ** 2:.3f}; {(sd.omega_n / exact - 1) * 100:+.2f} %)")

    print(f"\nEje de 300 kN cruzando el puente (f₁ = {ss.frequency_n_hz(1):.3f} Hz, flecha estática en centro P·L³/(48EI) = {300e3 * L ** 3 / (48 * EI) * 1e3:.2f} mm):")
    print(f"  {'v [m/s]':>7} {'v [km/h]':>8} {'tránsito [s]':>12} {'α = v/(2f₁L)':>13} {'DAF':>6}")
    for v in (20.0, 30.0, 40.0, 60.0):
        ml = MovingLoadOnBeam(ss, P=300e3, v=v)
        print(f"  {v:7.0f} {v * 3.6:8.0f} {ml.transit_time():12.2f} {v / (2 * ss.frequency_n_hz(1) * L):13.3f} {ml.dynamic_amplification_factor(n_modes=4, damping=0.02):6.3f}")
    print("El DAF crece con α hasta ~1,7 en el máximo teórico (α ≈ 0,6); a velocidades de carretera queda por debajo de 1,3 en este vano.")


if __name__ == "__main__":
    main()
