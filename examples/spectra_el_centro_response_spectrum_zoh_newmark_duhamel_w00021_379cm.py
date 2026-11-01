"""Espectro de respuesta de El Centro 1940 NS por tres integradores y el anclaje de la ficha W00021: S_d(0,444 s, 5 %) = 3,79 cm.

`ResponseSpectrum.compute_spectra` devuelve S_d, S_v (pseudo) y S_a (pseudo) para una malla de
periodos con tres motores: ZOH (solución exacta entre muestras, el defecto), Newmark de
aceleración promedio y la integral de Duhamel por convolución. Se mide el tiempo de cada uno,
la diferencia entre ellos y los valores clásicos del registro: PGA 0,349 g y, en T = 0,444 s,
S_d = 3,79 cm (W00021, obtenido con otro integrador en MATLAB). También la relación
S_a = ω²·S_d que define la pseudoaceleración y los datos para el gráfico tripartito.

Ejecutar:  python examples/spectra_el_centro_response_spectrum_zoh_newmark_duhamel_w00021_379cm.py
"""
import time
from pathlib import Path

import numpy as np

from seismodyn import ResponseSpectrum
from seismodyn.analysis.transient_csv import parse_accelerogram

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")


def main() -> None:
    ag, dt = REC.a_g * 9.81, REC.dt
    periods = np.concatenate([[0.05, 0.1, 0.2, 0.3, 0.4443, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]])
    print(f"El Centro NS: PGA = {REC.pga_g:.3f} g (ficha 0,349 g), {len(ag)} muestras × {dt} s = {REC.t[-1]:.1f} s\n")
    out = {}
    for method in ("zoh", "newmark", "duhamel"):
        t0 = time.perf_counter()
        Sd, Sv, Sa = ResponseSpectrum.compute_spectra(ag, dt, periods, damping=0.05, method=method)
        out[method] = (Sd, Sv, Sa, time.perf_counter() - t0)
    print(f"  {'T [s]':>6} {'S_d ZOH [cm]':>12} {'S_d Newmark':>11} {'S_d Duhamel':>11} {'S_v [cm/s]':>10} {'S_a [g]':>8} {'ω²S_d/S_a':>9}")
    for i, T in enumerate(periods):
        Sd, Sv, Sa = out["zoh"][0][i], out["zoh"][1][i], out["zoh"][2][i]
        print(f"  {T:6.3f} {Sd * 100:12.3f} {out['newmark'][0][i] * 100:11.3f} {out['duhamel'][0][i] * 100:11.3f} {Sv * 100:10.2f} {Sa / 9.81:8.3f} {(2 * np.pi / T) ** 2 * Sd / Sa:9.4f}")
    i = list(periods).index(0.4443)
    print(f"\nFicha W00021: S_d(T = 0,444 s, ξ = 5 %) = 3,79 cm → ZOH {out['zoh'][0][i] * 100:.3f} cm, Newmark {out['newmark'][0][i] * 100:.3f} cm, Duhamel {out['duhamel'][0][i] * 100:.3f} cm")
    print("Tiempos: " + ", ".join(f"{m} {out[m][3] * 1e3:.0f} ms" for m in out) + " (sin numba; con numba el ZOH baja a milisegundos).")
    trip = ResponseSpectrum.tripartite_data(*out["zoh"][:3], periods)
    print(f"Datos tripartitos listos: claves {list(trip)}; S_a máxima {out['zoh'][2].max() / 9.81:.2f} g en T = {periods[np.argmax(out['zoh'][2])]:.2f} s (amplificación {out['zoh'][2].max() / 9.81 / REC.pga_g:.2f} sobre la PGA).")


if __name__ == "__main__":
    main()
