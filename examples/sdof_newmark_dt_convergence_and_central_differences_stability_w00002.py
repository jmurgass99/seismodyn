"""Estudio del paso de tiempo (ficha W00002): convergencia de segundo orden de Newmark y límite de estabilidad de las diferencias centrales.

Mismo oscilador y registro de El Centro que la ficha (T = 0,4443 s). El registro se remuestrea
por interpolación lineal a dt = 0,02, 0,01, 0,005 y 0,0025 s y se integra con Newmark de
aceleración promedio: el pico converge y el error respecto al paso más fino cae ~4× al dividir
dt por 2 (orden 2); con el dt original (T/22) el pico sale un 3 % alto. Las diferencias centrales son condicionalmente estables (dt < T/π): se
muestra que un oscilador rígido de T = 0,05 s con dt = 0,02 s explota, y que con dt = 0,005 s
converge.

Ejecutar:  python examples/sdof_newmark_dt_convergence_and_central_differences_stability_w00002.py
"""
from pathlib import Path

import numpy as np

from seismodyn import DirectSolver, SDOFSystem
from seismodyn.analysis.transient_csv import parse_accelerogram

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")


def resample(dt: float):
    t = np.arange(0.0, REC.t[-1] + 1e-9, dt)
    return t, np.interp(t, REC.t, REC.a_g * 9.81)


def main() -> None:
    sdof = SDOFSystem(mass=3000.0, stiffness=600e3, damping_ratio=0.05)
    peaks = {}
    for dt in (0.02, 0.01, 0.005, 0.0025):
        t, ag = resample(dt)
        u, _, _ = DirectSolver.newmark_beta(sdof, t, -sdof.mass * ag)
        peaks[dt] = np.max(np.abs(u))
    ref = peaks[0.0025]
    print(f"Oscilador T = {sdof.period_n:.4f} s; pico de Newmark frente al paso de tiempo (referencia dt = 0,0025 s):")
    print(f"  {'dt [s]':>7} {'T/dt':>6} {'u_máx [cm]':>10} {'error rel.':>10} {'razón':>6}")
    prev = None
    for dt, p in peaks.items():
        err = abs(p - ref) / ref
        print(f"  {dt:7.4f} {sdof.period_n / dt:6.0f} {p * 100:10.4f} {err:10.2e} {'' if prev is None or err == 0 else f'{prev / err:6.1f}'}")
        prev = err
    print("El error cae ~4× al dividir dt por 2 (orden 2; el último cociente sube porque la referencia es dt = 0,0025 y no la solución exacta). "
          "La regla de la ficha (dt ≤ T/100) deja el error por debajo del 0,2 %; con dt = T/22 (el registro original) está en el 3 %.\n")

    for T_r, dt in ((0.05, 0.02), (0.05, 0.005)):
        rig = SDOFSystem(mass=3000.0, stiffness=(2 * np.pi / T_r) ** 2 * 3000.0, damping_ratio=0.05)
        t, ag = resample(dt)
        with np.errstate(over="ignore", invalid="ignore"):
            u_cd, _, _ = DirectSolver.central_differences(rig, t, -rig.mass * ag)
            u_nm, _, _ = DirectSolver.newmark_beta(rig, t, -rig.mass * ag)
        umax = np.max(np.abs(u_cd))
        estado = "INESTABLE (desborda)" if not np.isfinite(umax) or umax > 1e3 * np.max(np.abs(u_nm)) else f"estable, u_máx = {umax * 1e3:.3f} mm"
        print(f"Diferencias centrales con T = {T_r} s y dt = {dt} s (T/π = {T_r / np.pi:.4f} s): {estado}; Newmark da {np.max(np.abs(u_nm)) * 1e3:.3f} mm")
    print("Newmark de aceleración promedio es incondicionalmente estable; las diferencias centrales solo lo son con dt < T/π del modo más rígido, lo que las descarta en MDOF con modos altos.")


if __name__ == "__main__":
    main()
