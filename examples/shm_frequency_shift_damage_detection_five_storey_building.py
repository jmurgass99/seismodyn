"""Monitorización estructural por desplazamiento de frecuencias: detectar y graduar un daño en el primer piso a partir de una señal medida.

Edificio cortante de 5 pisos (20 t, 25 MN/m, ξ = 2 %). Las frecuencias sanas salen del modelo.
El daño es una pérdida del 30 % de rigidez en el primer piso: se simula la vibración libre del
edificio dañado (desplazamiento inicial proporcional al primer modo más una perturbación) y
`FrequencyIdentifier.from_response` extrae los picos de la FFT de la cubierta.
`DamageDetector` empareja cada frecuencia medida con la sana más próxima y calcula el índice
de Cawley-Adams D_n = 1 − (f_dañada/f_sana)² por modo, con la gravedad (leve/moderado/severo).

Ejecutar:  python examples/shm_frequency_shift_damage_detection_five_storey_building.py
"""
import numpy as np

from seismodyn import BuildingGenerator, DamageDetector, DirectSolver, FrequencyIdentifier

N, M_F, K_F = 5, 20_000.0, 25.0e6


def main() -> None:
    sano = BuildingGenerator.create_shear_building(N, M_F, K_F, damping_ratio=0.02)
    f_sano = sano.compute_modal_properties()["omegas"] / (2 * np.pi)
    k_dmg = np.full(N, K_F)
    k_dmg[0] *= 0.70
    dmg = BuildingGenerator.create_shear_building(N, M_F, k_dmg, damping_ratio=0.02)
    modal_d = dmg.compute_modal_properties()
    f_dmg = modal_d["omegas"] / (2 * np.pi)
    print(f"Frecuencias sanas [Hz]: {np.round(f_sano, 3)}")
    print(f"Frecuencias con −30 % de rigidez en el piso 1 [Hz]: {np.round(f_dmg, 3)}\n")

    dt, T_end = 0.005, 40.0
    t = np.arange(0.0, T_end, dt)
    u0 = 0.02 * modal_d["phi"][:, 0] / modal_d["phi"][-1, 0] + 0.004 * modal_d["phi"][:, 1] / abs(modal_d["phi"][-1, 1]) + 0.002 * modal_d["phi"][:, 2] / abs(modal_d["phi"][-1, 2])
    u, v, a = DirectSolver.solve_mdof_newmark(dmg, t, np.zeros((len(t), N)), u0=u0)
    medidas = FrequencyIdentifier.from_response(u[:, -1], dt, n_peaks=3, prominence_ratio=0.02)
    print(f"Frecuencias identificadas en la cubierta (FFT de {T_end:.0f} s a {1 / dt:.0f} Hz, resolución {1 / T_end:.3f} Hz): {np.round(medidas, 3)} Hz")
    det = DamageDetector(f_sano, alert_threshold=0.05).evaluate(medidas)
    print(f"\n  {'modo':>4} {'f sana [Hz]':>11} {'f medida [Hz]':>13} {'f exacta dañada':>15} {'D_n':>6} {'gravedad':>9}")
    for r in det["per_mode"]:
        print(f"  {r['mode_id']:4d} {r['f_healthy_hz']:11.3f} {r['f_measured_hz']:13.3f} {f_dmg[r['mode_id'] - 1]:15.3f} {r['damage_index']:6.3f} {r['severity']:>9}")
    print(f"\nPeor índice {det['worst_damage_index']:.3f} → alerta = {det['alert']}, veredicto: {det['verdict']}")
    print("El primer modo acusa más el daño en el primer piso (ahí tiene la mayor deformación); la resolución de la FFT (1/T) limita a qué frecuencias se detecta un cambio pequeño.")


if __name__ == "__main__":
    main()
