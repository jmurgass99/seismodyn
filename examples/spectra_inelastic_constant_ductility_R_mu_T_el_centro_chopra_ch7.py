"""Espectros inelásticos de ductilidad constante (R-μ-T) sobre El Centro: cuánto se puede reducir la resistencia para μ = 2 y 4 (Chopra cap. 7).

Para cada periodo se busca por bisección la fuerza de fluencia f_y de un oscilador
elastoplástico (ξ = 5 %) tal que la ductilidad alcanzada u_máx/u_y sea la objetivo. El factor
de reducción R = f_el/f_y se compara con las dos reglas clásicas: igual desplazamiento
(R = μ, periodos medios y largos) e igual energía (R = √(2μ − 1), periodos cortos de la
región sensible a la aceleración). En periodos muy cortos R tiende a 1: la estructura rígida
no puede «ahorrar» resistencia con ductilidad.

Ejecutar:  python examples/spectra_inelastic_constant_ductility_R_mu_T_el_centro_chopra_ch7.py
"""
from pathlib import Path

import numpy as np

from seismodyn import InelasticSpectrum
from seismodyn.analysis.transient_csv import parse_accelerogram

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
PERIODS = np.array([0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0])


def main() -> None:
    ag, dt = REC.a_g * 9.81, REC.dt
    print(f"El Centro, ξ = 5 %, oscilador elastoplástico (α = 0); tolerancia de ductilidad 5 %\n")
    for mu in (2.0, 4.0):
        r = InelasticSpectrum.constant_ductility(ag, dt, PERIODS, target_mu=mu, damping=0.05)
        print(f"μ objetivo = {mu:.0f}:  igual desplazamiento R = μ = {mu:.2f}; igual energía R = √(2μ−1) = {np.sqrt(2 * mu - 1):.2f}")
        print(f"  {'T [s]':>5} {'R':>6} {'μ alcanzada':>11} {'u_y [mm]':>8} {'u_máx [mm]':>10} {'S_a,y [g]':>9} {'S_a,el [g]':>10}")
        for i, T in enumerate(PERIODS):
            print(f"  {T:5.2f} {r['R'][i]:6.2f} {r['mu'][i]:11.2f} {r['u_y'][i] * 1e3:8.1f} {r['u_max'][i] * 1e3:10.1f} {r['Sa_y'][i] / 9.81:9.3f} {r['Sa_y'][i] * r['R'][i] / 9.81:10.3f}")
        print()
    print("La bisección acota R en [1, 8] y para en cuanto μ cae dentro del 5 %. Para μ = 2, R queda entre 1,5 (en 0,2 s, la zona donde la norma exige más resistencia a los sistemas rígidos) y 2,9; "
          "para μ = 4, R salta entre 2,9 y 6 de un periodo al siguiente. Las reglas R = μ y R = √(2μ−1) son medias sobre muchos registros: en uno solo R oscila con los picos del espectro.")


if __name__ == "__main__":
    main()
