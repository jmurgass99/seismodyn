"""Espectros de diseño de cinco normas para el mismo emplazamiento, el factor η de amortiguamiento de EC8 y el mapa NSR-10 por ciudad.

a_g = 0,25 g en suelo C/D: EN 1998-1 tipo 1 (`SeismicCode.ec8_elastic_spectrum`, en g, con η
para ξ = 2, 5, 10 y 20 %), y el despachador multinorma `design_spectrum` (m/s², ya dividido
por R o q) para EU, US (ASCE 7-22 §11.4 con S_S = 1,5·a_g, S_1 = 0,6·a_g), CO (NSR-10 §A.2.6) y SG;
la rama AU (AS 1170.4) se muestra aparte y su C_h(T) para la clase Ce se compara con la Tabla 6.4:
la rama corta 1,3 + 23,8·T hasta 0,1 s está tomada de la ayuda de RAM Structural System; la meseta
3,68, 1,25/T y 1,874/T² desde 1,5 s son los valores que suelen reproducirse de la tabla. Ninguno se
ha contrastado en la norma. Comprobaciones: meseta EC8 = 2,5·S·a_g; η = √(10/(5 + ξ)) ≥ 0,55; NSR-10
desde el mapa de ciudades (Bogotá y Cali en suelo D) con Fa/Fv interpolados de las Tablas
A.2.4-3/4.

Ejecutar:  python examples/spectra_design_codes_ec8_asce7_nsr10_as1170_same_site_and_damping_eta.py
"""
import numpy as np

from seismodyn import NSR10SeismicMap, SeismicCode
from seismodyn.seismology.codes_multi import design_spectrum

AG = 0.25
T = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])


def main() -> None:
    print(f"a_g = {AG} g; EC8 tipo 1 suelo C: S = 1,15, T_B = 0,2, T_C = 0,6, T_D = 2,0 s → meseta 2,5·S·a_g = {2.5 * 1.15 * AG:.4f} g\n")
    print(f"  {'T [s]':>5} " + " ".join(f"{'EC8 ξ=' + str(int(x * 100)) + '%':>9}" for x in (0.02, 0.05, 0.10, 0.20)) + f" {'η(ξ)':>26}")
    specs = {}
    for xi in (0.02, 0.05, 0.10, 0.20):
        eta = max(np.sqrt(10 / (5 + xi * 100)), 0.55)
        _, sa = SeismicCode.ec8_elastic_spectrum(ag=AG, soil="C", spectrum_type=1, eta=eta, periods=T)
        specs[xi] = (eta, sa)
    for i, t in enumerate(T):
        print(f"  {t:5.2f} " + " ".join(f"{specs[xi][1][i]:9.4f}" for xi in specs) + ("   η = " + ", ".join(f"{specs[xi][0]:.3f}" for xi in specs) if i == 0 else ""))
    print("S_e en g; ξ = 5 % es η = 1; con ξ = 20 % la meseta baja a 0,632 veces.\n")

    codes = ("EU", "US", "CO", "SG")
    print(f"Espectros de diseño elásticos (R = q = 1) en g para suelo C, a_g = {AG} g:")
    print(f"  {'T [s]':>5} " + " ".join(f"{c:>7}" for c in codes))
    tab = {c: design_spectrum(c, AG, T, soil_class="C", importance=1.0, R_or_q=1.0) / 9.80665 for c in codes}
    for i, t in enumerate(T):
        print(f"  {t:5.2f} " + " ".join(f"{tab[c][i]:7.3f}" for c in codes))
    print("EU y SG coinciden (misma tabla); US infiere S_S y S_1 de a_g, así que no sustituye a los mapas de ASCE 7.")
    Tau = np.array([0.0, 0.05, 0.1, 0.3, 1.0, 2.0])
    ch = design_spectrum("AU", 1.0, Tau, soil_class="Ce") / 9.80665   # a_g = 1, I = 1, R = 1 → C_h(T)
    ref = np.array([1.3 + 23.8 * t if t <= 0.1 else 3.68 if t <= 1.25 / 3.68 else 1.25 / t if t <= 1.5 else 1.874 / t ** 2 for t in Tau])
    dev = np.max(np.abs(ch / ref - 1))
    print("AU (AS 1170.4), C_h(T) de la clase Ce frente a la Tabla 6.4 (fuente secundaria):")
    print("  " + "  ".join(f"T = {t:4.2f}: {c:4.2f}/{r:4.2f}" for t, c, r in zip(Tau, ch, ref)))
    print(f"  desviación máxima {dev:.1%}; con a_g = {AG} g da {AG * ch[2]:.2f} g en la meseta.\n")

    for city in ("Bogotá", "Cali"):
        p = NSR10SeismicMap.lookup(city, soil="D")
        per, sa = SeismicCode.nsr10_spectrum(p["aa"], p["av"], p["fa"], p["fv"], p["i"], periods=T)
        print(f"NSR-10 {city} suelo D: Aa = {p['aa']}, Av = {p['av']}, Fa = {p['fa']:.2f}, Fv = {p['fv']:.2f} → meseta 2,5·Aa·Fa = {2.5 * p['aa'] * p['fa']:.3f} g, "
              f"T_C = 0,48·Av·Fv/(Aa·Fa) = {0.48 * p['av'] * p['fv'] / (p['aa'] * p['fa']):.3f} s; S_a(1 s) = {sa[list(T).index(1.0)]:.3f} g")
    print(f"Ciudades disponibles en el mapa: {len(NSR10SeismicMap.cities())} (subconjunto de la Tabla A.2.3-2; `add_city` para añadir).")


if __name__ == "__main__":
    main()
