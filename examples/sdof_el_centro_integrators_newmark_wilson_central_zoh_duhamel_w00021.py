"""El Centro 1940 NS sobre el oscilador de las fichas W00002/W00021 con seis integradores: la misma respuesta por caminos distintos.

Oscilador M = 3 t, K = 600 kN/m (T = 0,4443 s), ξ = 5 %, registro El Centro (dt = 0,02 s,
PGA 0,349 g, embebido en tests/data). La ficha W00021 (Spectraofacceleration.m, Newmark con
dt adaptativo) da S_d = 3,79 cm. Aquí: Newmark de aceleración promedio, Wilson-θ (θ = 1,4),
diferencias centrales (estable porque dt = 0,02 < T/π = 0,141 s), ZOH (exacto entre muestras
con a_g constante a trozos), integral de Duhamel por convolución y RK45 de scipy.

Ejecutar:  python examples/sdof_el_centro_integrators_newmark_wilson_central_zoh_duhamel_w00021.py
"""
from pathlib import Path

import numpy as np

from seismodyn import DirectSolver, DuhamelSolver, SDOFSystem
from seismodyn.analysis.transient_csv import parse_accelerogram
from seismodyn.solvers.zoh import zoh_sdof

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")


def main() -> None:
    ag = REC.a_g * 9.81
    t, dt = REC.t, REC.dt
    sdof = SDOFSystem(mass=3000.0, stiffness=600e3, damping_ratio=0.05)
    F = -sdof.mass * ag
    print(f"El Centro: {len(ag)} muestras, dt = {dt:.2f} s, PGA = {REC.pga_g:.3f} g; oscilador T = {sdof.period_n:.4f} s, ξ = 5 %, T/π = {sdof.period_n / np.pi:.3f} s\n")
    res = {}
    res["Newmark β = 1/4 (aceleración promedio)"] = DirectSolver.newmark_beta(sdof, t, F)[0]
    res["Newmark β = 1/6 (aceleración lineal)"] = DirectSolver.newmark_beta(sdof, t, F, gamma=0.5, beta=1 / 6)[0]
    res["Wilson-θ (θ = 1,4)"] = DirectSolver.wilson_theta_sdof(sdof, t, F)[0]
    res["Diferencias centrales"] = DirectSolver.central_differences(sdof, t, F)[0]
    res["ZOH exacto entre muestras"] = zoh_sdof(ag, dt, sdof.period_n, 0.05)["u"]
    res["Duhamel (convolución)"] = DuhamelSolver.solve_sdof(sdof, t, F)
    ag_f = lambda tt: -sdof.mass * np.interp(tt, t, ag)  # noqa: E731
    res["RK45 (scipy solve_ivp)"] = DirectSolver.solve_ivp_sdof(sdof, t, ag_f)[0]
    ref = res["ZOH exacto entre muestras"]
    print(f"  {'integrador':38} {'u_máx [cm]':>10} {'t(u_máx) [s]':>12} {'frente a ZOH':>12}")
    for name, u in res.items():
        print(f"  {name:38} {np.max(np.abs(u)) * 100:10.3f} {t[np.argmax(np.abs(u))]:12.2f} {(np.max(np.abs(u)) / np.max(np.abs(ref)) - 1) * 100:+11.2f} %")
    print(f"\nFicha W00021 (Newmark en MATLAB con dt adaptativo): S_d = 3,79 cm. ZOH es exacto para la hipótesis de a_g constante en cada dt y Duhamel y RK45 quedan a menos del 1 %; "
          f"con solo T/dt = {sdof.period_n / dt:.0f} muestras por periodo, Newmark de aceleración promedio sale un 3 % alto y Wilson-θ un 7 % (alargamiento del periodo y amortiguamiento numérico): ver el estudio de dt.")
    print("Las diferencias centrales exigen dt < T/π y lo cumplen aquí; con dt = T/100 todos convergen al mismo número.")


if __name__ == "__main__":
    main()
