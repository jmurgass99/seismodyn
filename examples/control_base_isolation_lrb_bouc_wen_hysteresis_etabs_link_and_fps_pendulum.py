"""Aislamiento de base: diseño de un LRB con histéresis de Bouc-Wen, propiedades de enlace para ETABS y aislador de péndulo de fricción.

LRB de Ø 800 mm con núcleo de plomo de 150 mm y 200 mm de goma (G = 0,4 MPa, σ_y plomo
10 MPa): `design_lrb` da K₂ (goma), Q_y (plomo) y K₁ = 10·K₂; el lazo histerético se integra
con Bouc-Wen bajo un desplazamiento armónico de ±150 mm y de él salen la rigidez efectiva
secante y el amortiguamiento equivalente β = E_D/(2π·K_eff·D²). `etabs_link_properties`
devuelve el diccionario de un Rubber Isolator (U2/U3 no lineales) para la OAPI. Por último el
péndulo de fricción: T_iso = 2π√(R/g) no depende de la masa; K_eff = W(1/R + μ/D) y
β = (2/π)·μ/(μ + D/R) (ASCE 7-22 §17.2.8).

Ejecutar:  python examples/control_base_isolation_lrb_bouc_wen_hysteresis_etabs_link_and_fps_pendulum.py
"""
import numpy as np

from seismodyn import FrictionPendulumIsolator
from seismodyn.control.base_isolation import design_lrb
from seismodyn.systems.fps_isolator import FPSInput, evaluate_fps
from seismodyn.systems.isolators import ElastomericIsolator


def main() -> None:
    lrb = design_lrb(D=0.80, D_pb=0.15, t_r=0.20)
    print(f"LRB Ø800/150 mm, 200 mm de goma: K₂ (goma) = {lrb.k2 / 1e6:.3f} MN/m, Q_y (plomo) = {lrb.q_y / 1e3:.0f} kN, K₁ = {lrb.k1 / 1e6:.2f} MN/m, D_y = Q_y/(K₁ − K₂) = {lrb.d_y * 1e3:.1f} mm")
    D, f_exc, dt = 0.15, 0.4, 0.002
    t = np.arange(0.0, 3.0 / f_exc, dt)
    u = D * np.sin(2 * np.pi * f_exc * t)
    v = 2 * np.pi * f_exc * D * np.cos(2 * np.pi * f_exc * t)
    F = np.array([lrb.get_force(ui, vi, dt) for ui, vi in zip(u, v)])
    last = t >= 2.0 / f_exc                                  # tercer ciclo, ya estabilizado
    E_D = float(np.trapezoid(F[last], u[last]))
    K_eff = (F[last].max() - F[last].min()) / (2 * D)
    beta = E_D / (2 * np.pi * K_eff * D ** 2)
    print(f"Bouc-Wen a ±{D * 1e3:.0f} mm: F_máx = {F[last].max() / 1e3:.0f} kN, K_eff secante = {K_eff / 1e6:.3f} MN/m, energía por ciclo = {E_D / 1e3:.1f} kJ, β_eff = {beta:.3f}")
    print(f"Bilineal cerrado: K_eff = K₂ + Q_y/D = {(lrb.k2 + lrb.q_y / D) / 1e6:.3f} MN/m, β = 4·Q_y·(D − D_y)/(2π·K_eff·D²) = {4 * lrb.q_y * (D - lrb.d_y) / (2 * np.pi * (lrb.k2 + lrb.q_y / D) * D ** 2):.3f}\n")

    iso = ElastomericIsolator(G=0.4e6, diameter=0.8, total_rubber_height=0.20)
    link = iso.etabs_link_properties(W=2.0e6, target_period=2.5, design_displacement=0.25)
    print("Rubber Isolator para ETABS (W = 2 MN, T = 2,5 s, D_d = 250 mm):")
    for k in ("LinkType", "U2_DOF", "U2_KE", "U2_K_eff", "U2_Yield", "U2_PostYieldRatio", "EffectivePeriod", "EffectiveDamping"):
        v_ = link[k]
        print(f"  {k:18} {v_ if isinstance(v_, str) else round(v_, 4)}")
    print()
    fps = evaluate_fps(FPSInput(W_kN=2000.0, radius_curvature_m=2.0, mu_friction=0.05, design_displacement_m=0.20))
    pend = FrictionPendulumIsolator(mu=0.05, weight=2.0e6, radius=2.0)
    print(f"FPS W = 2 000 kN, R = 2 m, μ = 0,05, D = 200 mm: K_eff = W(1/R + μ/D) = {fps.K_eff_kN_per_m:.0f} kN/m, T_eff = {fps.T_eff_s:.2f} s, F_y = μW = {fps.yield_force_kN:.0f} kN, β = (2/π)·μ/(μ + D/R) = {fps.damping_eff:.3f} ({fps.validation_level})")
    print(f"Periodo pendular puro T_iso = 2π√(R/g) = {pend.effective_period():.2f} s, independiente de la masa; k₂ = W/R = {pend.k2 / 1e6:.1f} MN/m; k₁ = μW/u_y = {pend.k1 / 1e6:.0f} MN/m")
    print("El LRB se afina con geometría (plomo y goma); el FPS con el radio: dos formas de llevar el periodo a 2,5–3 s y añadir 15–30 % de amortiguamiento.")


if __name__ == "__main__":
    main()
