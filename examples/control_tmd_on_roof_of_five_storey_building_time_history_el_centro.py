"""TMD en la cubierta de un edificio de 5 pisos bajo El Centro: historia temporal con y sin dispositivo y amortiguamiento modal equivalente.

Edificio cortante de 5 pisos (20 t, 25 MN/m, ξ = 2 % para que el TMD tenga algo que hacer).
El TMD se diseña con Den Hartog sobre el primer modo (masa modal efectiva y ω₁) con μ = 4 % de
la masa efectiva, y `ControlledMDOFResponse` lo acopla al nudo de cubierta (GDL adicional),
integra la respuesta sísmica (los GDL del TMD no reciben la excitación del suelo directamente)
y estima el amortiguamiento modal equivalente del conjunto. Se comparan desplazamiento de
cubierta, deriva máxima y carrera del TMD; el TMD ayuda contra la respuesta estacionaria y el
primer modo, poco contra el pico impulsivo inicial de un sismo.

Ejecutar:  python examples/control_tmd_on_roof_of_five_storey_building_time_history_el_centro.py
"""
from pathlib import Path

import numpy as np

from seismodyn import BuildingGenerator, ControlledMDOFResponse, DirectSolver, DynamicResults, TunedMassDamper
from seismodyn.analysis.transient_csv import parse_accelerogram

REC = parse_accelerogram(Path(__file__).resolve().parents[1] / "tests" / "data" / "El_Centro.m")
N, M_F, K_F, XI = 5, 20_000.0, 25.0e6, 0.02


def main() -> None:
    ag, t, dt = REC.a_g * 9.81, REC.t, REC.dt
    b = BuildingGenerator.create_shear_building(N, M_F, K_F, damping_ratio=XI)
    modal = b.compute_modal_properties()
    m_eff, om1 = modal["meff"][0], modal["omegas"][0]
    tmd = TunedMassDamper(main_mass=m_eff, main_stiffness=m_eff * om1 ** 2, main_damping_ratio=XI, mass_ratio=0.04)
    print(f"Edificio {N} pisos, ξ = {XI:.2f}: T₁ = {modal['periods'][0]:.3f} s, masa efectiva modo 1 = {m_eff / 1e3:.1f} t ({modal['meff_percentage'][0]:.0f} %)")
    print(f"TMD Den Hartog sobre el modo 1 (μ = 4 % de la masa efectiva): m_t = {tmd.m_t / 1e3:.2f} t, f_t = {tmd.omega_t / (2 * np.pi):.3f} Hz, ξ_t = {tmd.zeta_opt:.3f}, c_t = {tmd.c_t / 1e3:.1f} kN·s/m\n")

    F = (-b.mass_matrix @ np.outer(ag, np.ones(N)).T).T
    u0, v0, a0 = DirectSolver.solve_mdof_newmark(b, t, F)
    r0 = DynamicResults(t, u0, v0, a0, b).get_max_summary(np.full(N, 3.0))
    ctrl = ControlledMDOFResponse(b).attach_tmd(N - 1, tmd)
    t1, u1, v1, a1 = ctrl.seismic_response(ag, dt)
    r1 = DynamicResults(t1, u1[:, :N], v1[:, :N], a1[:, :N], b).get_max_summary(np.full(N, 3.0))
    print(f"  {'magnitud':30} {'sin TMD':>10} {'con TMD':>10} {'razón':>6}")
    for name, k in (("u cubierta máx [mm]", "max_displacement"), ("deriva máx [%]", "max_drift"), ("cortante basal máx [kN]", "max_base_shear")):
        f = 1e3 if "mm" in name else 100 if "%" in name else 1e-3
        print(f"  {name:30} {r0[k] * f:10.1f} {r1[k] * f:10.1f} {r1[k] / r0[k]:6.2f}")
    tail = t > 20.0
    print(f"  {'u cubierta RMS t > 20 s [mm]':30} {np.sqrt(np.mean(u0[tail, N - 1] ** 2)) * 1e3:10.2f} {np.sqrt(np.mean(u1[tail, N - 1] ** 2)) * 1e3:10.2f} {np.sqrt(np.mean(u1[tail, N - 1] ** 2)) / np.sqrt(np.mean(u0[tail, N - 1] ** 2)):6.2f}")
    print(f"  carrera del TMD respecto a la cubierta: {np.max(np.abs(u1[:, N] - u1[:, N - 1])) * 1e3:.0f} mm")
    print(f"\nAmortiguamiento modal equivalente del conjunto en el modo 1: {ctrl.equivalent_modal_damping(1):.3f} frente a {XI:.3f} del edificio solo.")
    print("El TMD recorta sobre todo la cola de la respuesta (RMS) y menos el pico; para sismo el control de desplazamientos pide más masa o aislamiento, no un TMD.")


if __name__ == "__main__":
    main()
