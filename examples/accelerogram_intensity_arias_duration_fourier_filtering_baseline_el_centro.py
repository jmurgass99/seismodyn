"""Procesado de un acelerograma: intensidad de Arias, duración significativa, contenido en frecuencia, filtrado y corrección de línea base (El Centro).

Métricas: PGA, intensidad de Arias I_A = π/(2g)·∫a² dt, duración D₅₋₉₅ (Trifunac-Brady),
duración acotada con umbral 0,05 g, frecuencia dominante por FFT y energía por bandas en
ventanas de 2 s. Después se integra la aceleración a velocidad y desplazamiento: sin corrección
de línea base el desplazamiento deriva; con `baseline_correction` (media y tendencia) y un
paso banda Butterworth 0,1–20 Hz (el Nyquist del registro es 25 Hz) y corrección de línea base también
en la velocidad, la PGV y la PGD quedan en valores físicos; el paso banda solo no basta.

Ejecutar:  python examples/accelerogram_intensity_arias_duration_fourier_filtering_baseline_el_centro.py
"""
from pathlib import Path

import numpy as np

from seismodyn import AccelerogramLoader, SignalProcessor
from seismodyn.analysis.transient_csv import parse_accelerogram
from seismodyn.analysis.wavelet_intensity import intensity_metrics, stft_energy_bands

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")


def integrate(a: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    v = np.concatenate([[0.0], np.cumsum(0.5 * (a[1:] + a[:-1]) * dt)])
    d = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    return v, d


def main() -> None:
    ag, dt = REC.a_g * 9.81, REC.dt
    info = AccelerogramLoader.info(ag, dt)
    im = intensity_metrics(ag, dt, code="ASCE")
    print(f"El Centro NS: {info['n_samples']} muestras, {info['duration_s']:.1f} s, PGA = {info['pga_g']:.3f} g")
    print(f"  Intensidad de Arias I_A = {im.arias_total:.3f} m/s; D₅₋₉₅ = {im.duration_5_95_s:.1f} s; duración acotada (|a| > 0,05 g) = {im.bracketed_duration_s:.1f} s")
    f, amp = SignalProcessor.get_fft(ag, dt)
    print(f"  Frecuencia dominante (FFT): {f[np.argmax(amp[1:]) + 1]:.2f} Hz; el 90 % de la amplitud espectral está por debajo de {f[np.searchsorted(np.cumsum(amp) / amp.sum(), 0.9)]:.1f} Hz")
    bands = [(0.1, 1.0), (1.0, 3.0), (3.0, 10.0), (10.0, 25.0)]
    E = stft_energy_bands(ag, dt, bands, window_s=2.0)
    tot = E.sum(axis=0)
    print("  Energía por banda (toda la duración): " + ", ".join(f"{lo}–{hi} Hz {e / tot.sum() * 100:.0f} %" for (lo, hi), e in zip(bands, tot)))
    print(f"  Ventana de 2 s con más energía: t = {2 * np.argmax(E.sum(axis=1)):.0f}–{2 * np.argmax(E.sum(axis=1)) + 2:.0f} s\n")

    v0, d0 = integrate(ag, dt)
    a_bc = SignalProcessor.baseline_correction(ag)
    a_bp = SignalProcessor.apply_butterworth_filter(a_bc, dt, low_cut=0.1, high_cut=20.0, order=4)
    v_bp, _ = integrate(a_bp, dt)
    v_bl = SignalProcessor.baseline_correction(v_bp)
    d_bl = np.concatenate([[0.0], np.cumsum(0.5 * (v_bl[1:] + v_bl[:-1]) * dt)])
    print(f"  {'tratamiento':40} {'PGA [g]':>8} {'PGV [cm/s]':>10} {'PGD [cm]':>8} {'d(final) [cm]':>13}")
    for name, a in (("crudo", ag), ("línea base (media + tendencia) en a", a_bc), ("+ paso banda 0,1–20 Hz", a_bp)):
        v, d = integrate(a, dt)
        print(f"  {name:40} {np.max(np.abs(a)) / 9.81:8.3f} {np.max(np.abs(v)) * 100:10.1f} {np.max(np.abs(d)) * 100:8.1f} {d[-1] * 100:13.1f}")
    print(f"  {'+ línea base en la velocidad (Boore 2001)':40} {np.max(np.abs(a_bp)) / 9.81:8.3f} {np.max(np.abs(v_bl)) * 100:10.1f} {np.max(np.abs(d_bl)) * 100:8.1f} {d_bl[-1] * 100:13.1f}")
    print("\nEl registro crudo acumula deriva en el desplazamiento (d final ≠ 0) y la PGA apenas cambia con ningún tratamiento. Quitar media y tendencia a la aceleración fuerza d(final) ≈ 0 por construcción, "
          "pero el paso banda solo NO arregla el desplazamiento: el residuo de baja frecuencia y el transitorio de borde del filtro se amplifican al integrar dos veces. "
          "Hace falta corregir también la línea base de la velocidad (Boore 2001); así PGV = 33 cm/s, el valor clásico de El Centro NS (Chopra, Fig. 6.1.4: 33,1 cm/s), y PGD = 10 cm (Chopra publica 21 cm con otro procesado: el desplazamiento depende del filtrado, la PGV y la PGA no). "
          "Para espectros de respuesta la deriva no importa; para desplazamientos de aisladores sí.")


if __name__ == "__main__":
    main()
