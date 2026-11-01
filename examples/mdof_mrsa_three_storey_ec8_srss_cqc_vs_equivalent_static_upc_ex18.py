"""Análisis modal espectral de un edificio de 3 pisos con el espectro elástico de EC8: SRSS frente a CQC y frente a la fuerza estática equivalente (UPC Ej. 18/19).

Masas 200, 150 y 100 t; rigideces 30, 20 y 10 MN/m; alturas 3, 6 y 9 m. Espectro elástico
EN 1998-1 tipo 1, suelo C (S = 1,15, T_B = 0,2, T_C = 0,6, T_D = 2,0), a_g = 0,25 g, ξ = 5 %.
`ModalResponseSpectrumAnalysis` combina por SRSS y por CQC (Der Kiureghian); como los
periodos están bien separados ambas coinciden. El cortante basal se contrasta con el método
de la fuerza lateral de EC8 §4.3.3.2.2: F_b = S_e(T₁)·m·λ con λ = 0,85 (T₁ ≤ 2·T_C, más de
dos plantas).

Ejecutar:  python examples/mdof_mrsa_three_storey_ec8_srss_cqc_vs_equivalent_static_upc_ex18.py
"""
import numpy as np

from seismodyn import BuildingGenerator, ModalResponseSpectrumAnalysis, SeismicCode

MASSES = np.array([2e5, 1.5e5, 1e5])
STIFFS = np.array([3e7, 2e7, 1e7])
HEIGHTS = np.array([3.0, 6.0, 9.0])
AG, SOIL = 0.25, "C"


def main() -> None:
    b = BuildingGenerator.create_shear_building(3, MASSES, STIFFS, damping_ratio=0.05)
    modal = b.compute_modal_properties()
    p, sa_g = SeismicCode.ec8_elastic_spectrum(ag=AG, soil=SOIL, spectrum_type=1, eta=1.0)
    sa = lambda T: float(np.interp(T, p, sa_g)) * 9.80665  # noqa: E731
    mrsa = ModalResponseSpectrumAnalysis(b, sa, damping=0.05, storey_heights=HEIGHTS)
    srss, cqc = mrsa.run("SRSS"), mrsa.run("CQC")
    print(f"Modos: T = {np.round(modal['periods'], 3)} s; M_eff = {np.round(modal['meff_percentage'], 1)} %; Σ = {sum(modal['meff_percentage']):.1f} %")
    print(f"S_e(T_n) = {np.round(np.array(srss['Sa']) / 9.80665, 3)} g (meseta 2,5·S·a_g = {2.5 * 1.15 * AG:.3f} g)\n")
    print(f"  {'magnitud':34} {'SRSS':>12} {'CQC':>12}")
    for i in range(3):
        print(f"  {'desplazamiento piso ' + str(i + 1) + ' [mm]':34} {srss['u_comb'][i] * 1e3:12.2f} {cqc['u_comb'][i] * 1e3:12.2f}")
    for i in range(3):
        print(f"  {'cortante piso ' + str(i + 1) + ' [kN]':34} {srss['V_comb'][i] / 1e3:12.1f} {cqc['V_comb'][i] / 1e3:12.1f}")
    print(f"  {'cortante basal [kN]':34} {srss['base_shear'] / 1e3:12.1f} {cqc['base_shear'] / 1e3:12.1f}")
    print(f"  {'momento de vuelco [kN·m]':34} {srss['overturning_moment'] / 1e3:12.1f} {cqc['overturning_moment'] / 1e3:12.1f}")
    T1, m_tot = modal["periods"][0], MASSES.sum()
    Fb = sa(T1) * m_tot * 0.85
    print(f"\nFuerza lateral equivalente EC8 §4.3.3.2.2: F_b = S_e(T₁ = {T1:.3f} s)·m·λ = {sa(T1) / 9.80665:.3f} g × {m_tot / 1e3:.0f} t × 0,85 = {Fb / 1e3:.1f} kN "
          f"({Fb / srss['base_shear'] * 100:.0f} % del SRSS). λ = 0,85 ya descuenta la masa que no participa en el primer modo.")
    print(f"SRSS y CQC difieren {abs(srss['base_shear'] / cqc['base_shear'] - 1) * 100:.2f} % porque T₂/T₁ = {modal['periods'][1] / T1:.2f}: los modos están separados y la correlación es pequeña.")


if __name__ == "__main__":
    main()
