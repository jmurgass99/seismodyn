"""Cargas de corta duración: escalón, impulso y espectros de choque de pulsos rectangular, semiseno y triangular (Chopra cap. 4).

Oscilador sin amortiguar de T = 1 s. Comprobaciones cerradas: un escalón súbito produce
u_máx = 2·u_st; un pulso corto (t_d = T/100) de impulso I produce u_máx = I/(m·ω_n). El espectro de choque
R_d = u_máx/(F₀/k) frente a t_d/T da los valores clásicos: rectangular 2,0 para t_d/T ≥ 0,5,
semiseno 1,77 hacia t_d/T ≈ 0,8 y triangular simétrico ≈ 1,5. Son los números con los que se
dimensiona una explosión, un impacto o una pisada corta sin análisis paso a paso.

Ejecutar:  python examples/sdof_step_pulse_loads_and_shock_spectrum_chopra_ch4.py
"""
import numpy as np

from seismodyn import DirectSolver, Pulse, SDOFSystem, ShockSpectrum

T = 1.0
sdof = SDOFSystem(mass=1.0, stiffness=(2 * np.pi / T) ** 2, damping_ratio=0.0)


def main() -> None:
    t = np.linspace(0.0, 4 * T, 4001)
    u_step, _, _ = DirectSolver.newmark_beta(sdof, t, Pulse.rectangular(1.0, 10 * T)(t))
    print(f"Escalón súbito F₀ = 1: u_máx/u_st = {np.max(u_step) * sdof.stiffness:.4f} (cerrada: 2,0) en t = {t[np.argmax(u_step)]:.3f} s (T/2 = {T / 2:.1f})")
    t_d = 0.01 * T
    t_fine = np.linspace(0.0, 4 * T, 40001)  # dt = t_d/100 para que el pulso quede bien muestreado
    u_imp, _, _ = DirectSolver.newmark_beta(sdof, t_fine, Pulse.rectangular(1.0, t_d)(t_fine))
    print(f"Pulso rectangular corto t_d = T/100: impulso I = F₀·t_d = {t_d:.4f} N·s → u_máx = {np.max(np.abs(u_imp)) * 1e3:.4f} mm; "
          f"cerrada 2·(F₀/k)·sin(π·t_d/T) = {2 / sdof.stiffness * np.sin(np.pi * t_d / T) * 1e3:.4f} mm; aproximación impulsiva I/(m·ω_n) = {t_d / (sdof.mass * sdof.omega_n) * 1e3:.4f} mm\n")

    ratios = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.8, 1.0, 1.25, 1.5, 2.0])
    print(f"  {'t_d/T':>6} {'rectangular':>12} {'semiseno':>9} {'triangular':>11}")
    specs = {name: ShockSpectrum.compute(fac, 1.0, ratios * T, T_struct=T, damping=0.0)
             for name, fac in (("rect", Pulse.rectangular), ("sine", Pulse.half_sine), ("tri", Pulse.triangular))}
    for i, r in enumerate(ratios):
        print(f"  {r:6.2f} {specs['rect'][i]:12.3f} {specs['sine'][i]:9.3f} {specs['tri'][i]:11.3f}")
    print(f"\nMáximos: rectangular {specs['rect'].max():.3f} (clásico 2,0 desde t_d/T = 0,5), semiseno {specs['sine'].max():.3f} en t_d/T = {ratios[np.argmax(specs['sine'])]:.2f} "
          f"(clásico 1,77 hacia 0,8), triangular {specs['tri'].max():.3f} (clásico ≈ 1,5).")
    print("Para t_d/T < 0,25 los tres pulsos tienden a la respuesta impulsiva: solo importa el área del pulso, no su forma.")


if __name__ == "__main__":
    main()
