"""Pórtico plano con elementos viga-columna de Euler-Bernoulli: periodo fundamental frente a la idealización de edificio cortante y efecto de la flexibilidad de la cimentación.

Pórtico de 10 m de luz y 5 m de altura, pilares HEB 300 (A = 149,1 cm², I = 25 170 cm⁴) y
dintel IPE 400 (A = 84,5 cm², I = 23 130 cm⁴), E = 210 GPa, masa de forjado 40 t repartida en
los dos nudos superiores. `FrameAssembler` monta M (consistente + masas puntuales) y K,
empotra las bases y condensa los giros sin masa. Se compara T₁ con la idealización de edificio
cortante con dintel rígido (k = 24·EI_c/H³) y se añaden resortes rotacionales en las bases
(interacción suelo-estructura, K_θ = 100 y 20 MN·m/rad) para ver cuánto se alarga el periodo.

Ejecutar:  python examples/fem_portal_frame_2d_beam_elements_modal_vs_shear_idealization_and_ssi_springs.py
"""
import numpy as np

from seismodyn import FrameAssembler

E, RHO = 210e9, 7850.0
A_C, I_C = 1.491e-2, 2.517e-4
A_B, I_B = 8.446e-3, 2.313e-4
H, L, M_FLOOR = 5.0, 10.0, 40_000.0


def portal(k_rot: float | None = None, beam_stiff: float = 1.0):
    asm = FrameAssembler()
    for i, xy in enumerate([(0.0, 0.0), (0.0, H), (L, H), (L, 0.0)]):
        asm.add_node(i, xy)
    asm.add_element(0, 1, E=E, A=A_C, I=I_C, rho=RHO)
    asm.add_element(1, 2, E=E, A=A_B, I=I_B * beam_stiff, rho=RHO)
    asm.add_element(3, 2, E=E, A=A_C, I=I_C, rho=RHO)
    for n in (1, 2):
        asm.add_point_mass(n, "u", M_FLOOR / 2)
        asm.add_point_mass(n, "v", M_FLOOR / 2)
    if k_rot is None:
        asm.fix_node(0)
        asm.fix_node(3)
    else:
        asm.fix_node(0, dofs=("u", "v"))
        asm.fix_node(3, dofs=("u", "v"))
        asm.add_node_spring(0, "rot", k_rot)
        asm.add_node_spring(3, "rot", k_rot)
    return asm.to_mdof_system(lumped=False)


def main() -> None:
    sys_fix = portal()
    modal = sys_fix.compute_modal_properties()
    print(f"Pórtico empotrado: {sys_fix.mass_matrix.shape[0]} GDL con masa tras condensar giros; T = {np.round(modal['periods'][:3], 4)} s (los tres primeros)")
    print(f"Masa sísmica horizontal {modal['total_mass'] / 1e3:.1f} t; masa efectiva por modo {np.round(modal['meff_percentage'][:3], 1)} % (suma de los seis {modal['meff_percentage'].sum():.1f} %)")
    k_rigid = 24 * E * I_C / H ** 3
    m_eff = M_FLOOR + RHO * (A_B * L + A_C * H)        # forjado + dintel + mitad de pilares, aprox.
    T_shear = 2 * np.pi * np.sqrt(m_eff / k_rigid)
    print(f"Idealización de edificio cortante con dintel rígido: k = 24·EI_c/H³ = {k_rigid / 1e6:.2f} MN/m, m ≈ {m_eff / 1e3:.1f} t → T = {T_shear:.4f} s "
          f"({(modal['periods'][0] / T_shear - 1) * 100:+.1f} % respecto al FEM: el dintel IPE 400 no es rígido)")
    T_stiff = portal(beam_stiff=1e4).compute_modal_properties()["periods"][0]
    print(f"Con el dintel 10⁴ veces más rígido el FEM da T₁ = {T_stiff:.4f} s, {(T_stiff / T_shear - 1) * 100:+.1f} % de la fórmula cerrada (la diferencia restante es la masa distribuida de los pilares).\n")
    print(f"  {'base':>28} {'T₁ [s]':>8} {'ΔT₁':>7}")
    print(f"  {'empotrada':>28} {modal['periods'][0]:8.4f} {'—':>7}")
    for k_rot in (1e9, 1e8, 2e7):
        T1 = portal(k_rot=k_rot).compute_modal_properties()["periods"][0]
        print(f"  {f'resorte K_θ = {k_rot / 1e6:.0f} MN·m/rad':>28} {T1:8.4f} {(T1 / modal['periods'][0] - 1) * 100:+6.1f} %")
    print("\nLa rigidez rotacional de los pilares 4EI_c/H = %.0f MN·m/rad fija la escala: un resorte de 20 MN·m/rad alarga el periodo un tercio." % (4 * E * I_C / H / 1e6))


if __name__ == "__main__":
    main()
