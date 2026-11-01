"""Acelerograma artificial estocástico (fuente puntual de Boore con envolvente de Saragoni-Hart) frente a El Centro: espectro e intensidad.

Cuando no hay registros, `generate_stochastic_accelerogram` filtra ruido blanco con un
espectro fuente-trayecto-sitio (M_w = 6,5, R = 30 km, V_s30 = 760 m/s) y una envolvente temporal,
escalado a la PGA objetivo (0,349 g, la de El Centro). Se comparan tres realizaciones (semillas
1, 2, 3) con el registro real: espectro de respuesta a ξ = 5 %, intensidad de Arias y duración
significativa. Es una herramienta de anteproyecto para ejercitar IDA y espectros, no un
sustituto de la selección y el escalado de registros de la norma.

Ejecutar:  python examples/accelerogram_stochastic_boore_saragoni_hart_vs_el_centro_spectrum.py
"""
from pathlib import Path

import numpy as np

from seismodyn.analysis.transient_csv import parse_accelerogram
from seismodyn.analysis.wavelet_intensity import intensity_metrics
from seismodyn.seismology.stochastic import StochasticInput, generate_stochastic_accelerogram
from seismodyn.solvers.zoh import zoh_response_spectrum

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
T = np.array([0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])


def main() -> None:
    ag_real, dt_real = REC.a_g * 9.81, REC.dt
    S_real = zoh_response_spectrum(ag_real, dt_real, T, 0.05)["Sa"] / 9.81
    rows = {"El Centro (real)": (ag_real, dt_real, S_real)}
    for seed in (1, 2, 3):
        inp = StochasticInput(duration_s=30.0, dt_s=0.01, Mw=6.5, R_km=30.0, Vs30_m_s=760.0, PGA_target_g=REC.pga_g, seed=seed)
        a = generate_stochastic_accelerogram(inp)
        rows[f"estocástico semilla {seed}"] = (a, 0.01, zoh_response_spectrum(a, 0.01, T, 0.05)["Sa"] / 9.81)
    print(f"  {'registro':24} {'PGA [g]':>7} {'I_A [m/s]':>9} {'D₅₋₉₅ [s]':>9} " + " ".join(f"{'Sa(' + str(t) + ')':>8}" for t in T))
    for name, (a, dt, Sa) in rows.items():
        im = intensity_metrics(a, dt)
        print(f"  {name:24} {np.max(np.abs(a)) / 9.81:7.3f} {im.arias_total:9.3f} {im.duration_5_95_s:9.1f} " + " ".join(f"{s:8.3f}" for s in Sa))
    sto = np.array([rows[k][2] for k in rows if k.startswith("estoc")])
    print(f"\nMedia de las tres realizaciones / El Centro por periodo: " + ", ".join(f"{t}s {m / r:.2f}" for t, m, r in zip(T, sto.mean(axis=0), S_real)))
    print("A igual PGA el artificial es más rico en frecuencias altas y pobre en 1–2 s que El Centro: ajustar M_w, R y V_s30 o escalar al espectro objetivo antes de usarlo en diseño.")


if __name__ == "__main__":
    main()
