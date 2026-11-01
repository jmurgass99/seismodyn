"""PBEE: curvas de fragilidad lognormales, curva de peligrosidad, pérdida esperada anual y modelo de pérdidas FEMA P-58.

Pórtico de hormigón con fragilidad tipo HAZUS en deriva (leve 0,33 %, moderado 0,67 %, extenso
2 %, completo 5,3 %; β = 0,5) y costes de reparación por estado. Peligrosidad λ(IM) = k₀·IM^(−k)
ajustada a tres puntos (0,1 g: 0,02/año; 0,3 g: 0,002; 0,6 g: 0,0002) → IM de 475 y 2 475 años.
Respuesta deriva–IM lineal tomada del análisis dinámico (1,2 % a 0,25 g). La pérdida esperada
anual sale de convolucionar E[L | IM] con |dλ/dIM|. Después el modelo de pérdida de FEMA P-58
(EaRL, miembro estructural SM1) y la fragilidad lognormal del servicio tipado.

Ejecutar:  python examples/pbee_fragility_hazard_expected_annual_loss_and_fema_p58_loss_model.py
"""
import numpy as np

from seismodyn import FragilityCurve, HazardCurve, LossEstimator
from seismodyn.risk.loss_model import FEMAP58LossModel
from seismodyn.services.pbee import FragilityInput, lognormal_fragility

DRIFT_AT_025G = 0.012


def main() -> None:
    fc = FragilityCurve.hazus_drift_default("Pórtico RC 4 pisos")
    drifts = np.array([0.002, 0.005, 0.01, 0.02, 0.03, 0.05])
    P = fc.exceedance_probs(drifts)
    print(f"Fragilidad «{fc.name}» (EDP = {fc.edp_name}): P(DS ≥ ds | deriva)")
    print(f"  {'deriva [%]':>10} " + " ".join(f"{ds.name:>9}" for ds in fc.damage_states) + f" {'estado ≥ 50 %':>14}")
    for i, d in enumerate(drifts):
        print(f"  {d * 100:10.2f} " + " ".join(f"{P[i, j]:9.3f}" for j in range(len(fc.damage_states))) + f" {fc.severity_at(d):>14}")

    hz = HazardCurve.fit(np.array([0.1, 0.3, 0.6]), np.array([0.02, 0.002, 0.0002]))
    print(f"\nPeligrosidad λ = k₀·IM^(−k): k₀ = {hz.k0:.4e}, k = {hz.k:.3f}; IM(475 años) = {hz.im_at_return_period(475):.3f} g, IM(2 475 años) = {hz.im_at_return_period(2475):.3f} g")
    le = LossEstimator(fc)
    edp_vs_im = lambda im: DRIFT_AT_025G * im / 0.25  # noqa: E731
    for im in (hz.im_at_return_period(475), hz.im_at_return_period(2475)):
        lg = le.loss_given_edp(edp_vs_im(im))
        print(f"  IM = {im:.3f} g → deriva {edp_vs_im(im) * 100:.2f} %: coste esperado {lg['expected_cost'] / 1e3:.0f} kUSD, {lg['expected_time_days']:.0f} días, P(sin daño) = {lg['occurrence_probs'][0]:.3f}")
    eal = le.expected_annual_loss(edp_vs_im, hz, np.linspace(0.02, 1.5, 150))
    print(f"Pérdida esperada anual EAL = {eal['EAL'] / 1e3:.1f} kUSD/año ({eal['EAL'] / 600e3 * 100:.2f} % del coste de reposición de 600 kUSD al año)\n")

    sm1 = FEMAP58LossModel.structural_member_1()
    print(f"FEMA P-58 / EaRL «{sm1.name}» (capacidad {sm1.capacity:,.0f} USD): pérdida esperada frente a la deriva")
    print("  " + " ".join(f"{d * 100:.1f} % → {sm1.calculate_loss(d) / 1e3:.0f} k" for d in (0.005, 0.01, 0.02, 0.035, 0.065, 0.10)))
    fr = lognormal_fragility(FragilityInput(median_intensity=0.45, beta=0.4, intensities=[0.1, 0.2, 0.3, 0.45, 0.6, 0.9]))
    print(f"\nServicio tipado: fragilidad lognormal (mediana 0,45 g, β = 0,4): " + ", ".join(f"{i:.2f} g → {p:.3f}" for i, p in zip(fr.intensities, fr.probabilities)))
    print("Los parámetros HAZUS son ilustrativos: para un edificio concreto hay que sustituirlos por fragilidades de componentes (FEMA P-58) o derivadas de IDA.")


if __name__ == "__main__":
    main()
