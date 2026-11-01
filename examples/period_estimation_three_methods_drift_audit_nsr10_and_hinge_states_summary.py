"""Tres herramientas de revisión: periodo fundamental por tres métodos, auditoría de derivas NSR-10 y resumen de estados de rótulas plásticas.

1. `estimate_periods` para el pórtico de 4 pisos (I agrietada = 0,5·I_g): cociente de Rayleigh
   con forma lineal, autovalores y la fórmula empírica EC8 Ec. 4.6 T = 0,075·H^0,75.
2. `StoryDriftAuditor` con R = 5 y límite 1 % (NSR-10 A.6): derivas inelásticas = R × elásticas
   a partir de desplazamientos nodales por piso en X e Y.
3. `parse_hinge_states_vectorized` sobre una tabla de rótulas (como la que exporta SAP2000 o
   ETABS tras un pushover): conteo por paso y estado, y peor estado por rótula (escala
   A-B-IO-LS-CP-C-D-E de ASCE 41).

Ejecutar:  python examples/period_estimation_three_methods_drift_audit_nsr10_and_hinge_states_summary.py
"""
from seismodyn import PeriodEstimationInput, estimate_periods, hinge_max_states, hinge_summary, parse_hinge_states_vectorized
from seismodyn.analysis.drift_audit import DriftStoreyData, StoryDriftAuditor


def main() -> None:
    pe = estimate_periods(PeriodEstimationInput(H_total=12.5, n_stories=4, masses=(117.6e3, 116.7e3, 116.7e3, 102.4e3), heights=(3.5, 6.5, 9.5, 12.5),
                                                story_stiffness=(2.4e8, 2.0e8, 1.8e8, 1.6e8)))
    print("Periodo fundamental del pórtico de 4 pisos (I_cr = 0,5·I_g):")
    for n in pe.notes:
        print("  ", n)
    print(f"  Relación T_eigen/T_EC8 = {pe.T_eigen / pe.T_ec8:.2f}: la fórmula empírica (sin agrietar, con tabiques) suele quedar corta frente al modelo agrietado.\n")

    storeys = [DriftStoreyData("N1", 3.5, 0.0055, 0.0030), DriftStoreyData("N2", 6.5, 0.0128, 0.0070), DriftStoreyData("N3", 9.5, 0.0190, 0.0105), DriftStoreyData("N4", 12.5, 0.0230, 0.0128)]
    audit = StoryDriftAuditor(R_factor=5.0, limit=0.010).audit_storey_drifts(storeys)
    print("Auditoría de derivas NSR-10 (R = 5, límite 1 % de la altura de piso):")
    print(f"  {'nivel':>5} {'h [m]':>5} {'δ_el,x [%]':>10} {'δ_in,x [%]':>10} {'δ_in,y [%]':>10} {'máx [%]':>7} cumple")
    for r in audit:
        print(f"  {r.storey_name:>5} {r.height_m:5.1f} {r.elastic_drift_x * 100:10.3f} {r.inelastic_drift_x * 100:10.3f} {r.inelastic_drift_y * 100:10.3f} {r.max_drift_ratio * 100:7.3f} {r.ok}")
    print(f"  Niveles que no cumplen: {[r.storey_name for r in audit if not r.ok]} (el desplazamiento elástico se multiplica por R antes de compararlo con el límite).\n")

    tabla = []
    estados = {"B1": ["B", "IO", "LS", "CP"], "B2": ["B", "B", "IO", "LS"], "C1": ["A", "B", "B", "IO"], "C2": ["A", "A", "B", "B"]}
    for frame, seq in estados.items():
        for step, st in enumerate(seq, start=1):
            tabla.append({"frame_name": frame, "hinge_id": "H1", "step": step, "state": st, "value": 0.004 * step * (1.5 if frame.startswith("B") else 1.0)})
    df = parse_hinge_states_vectorized(tabla)
    print("Rótulas plásticas (4 elementos × 4 pasos de pushover):")
    print(hinge_summary(df).to_string())
    print("\nPeor estado alcanzado por rótula:")
    print(hinge_max_states(df).to_string(index=False))
    print("\nLas vigas B1/B2 llegan a CP/LS y los pilares se quedan en IO/B: mecanismo de viga débil-pilar fuerte, que es lo que se busca.")


if __name__ == "__main__":
    main()
