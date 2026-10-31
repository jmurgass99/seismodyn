"""Memoria DDBD paso-a-paso (Priestley & Calvi 2007).

Sustituye el documento LaTeX artesanal Reporte_DDBD.tex por una memoria
generada automaticamente desde el codigo. Garantiza que el codigo y la
memoria nunca divergen.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

try:
    from handcalcs.decorator import handcalc
    _HAS_HANDCALCS = True
except ImportError:
    _HAS_HANDCALCS = False
    def handcalc(*args, **kwargs):
        def deco(f): return f
        return deco


@dataclass
class DDBDMemoResult:
    """Resultado completo del procedimiento DDBD con LaTeX."""
    delta_d_mm: float
    Me_t: float
    He_m: float
    xi_eq_pct: float
    Te_s: float
    Ke_MN_per_m: float
    Vb_kN: float
    latex: str = ""
    notes: list[str] = field(default_factory=list)


@handcalc(override="long", precision=3)
def _ddbd_sdof_equivalent(m1, m2, m3, m4, d1, d2, d3, d4, h1, h2, h3, h4):
    """Conversion MDOF a SDOF equivalente DDBD (4 pisos)."""
    sum_mD = m1 * d1 + m2 * d2 + m3 * d3 + m4 * d4
    sum_mD2 = m1 * d1 ** 2 + m2 * d2 ** 2 + m3 * d3 ** 2 + m4 * d4 ** 2
    sum_mDh = m1 * d1 * h1 + m2 * d2 * h2 + m3 * d3 * h3 + m4 * d4 * h4
    delta_d = sum_mD2 / sum_mD
    M_e = sum_mD ** 2 / sum_mD2
    H_e = sum_mDh / sum_mD
    return delta_d, M_e, H_e


@handcalc(override="long", precision=3)
def _ddbd_xi_eq_rc_frame(mu):
    """Amortiguamiento equivalente Priestley Eq. 3.17a (RC frame)."""
    xi_eq = 0.05 + 0.565 * (mu - 1) / (mu * math.pi)
    return xi_eq


@handcalc(override="long", precision=3)
def _ddbd_base_shear(M_e, T_e, delta_d):
    """Cortante basal desde rigidez efectiva K_e."""
    K_e = 4 * (math.pi ** 2) * M_e / (T_e ** 2)
    V_b = K_e * delta_d
    return K_e, V_b


def ddbd_4story_memo(masses_kg, deltas_mm, heights_m, mu_target, T_e_s):
    """Genera memoria DDBD completa para edificio 4 pisos shear-frame.

    Args:
        masses_kg: tupla de 4 floats (m1..m4) en kg
        deltas_mm: tupla de 4 floats (perfil objetivo Delta_i) en mm
        heights_m: tupla de 4 floats (alturas z_i) en m
        mu_target: ductilidad objetivo
        T_e_s: periodo efectivo (s) leido del espectro reducido

    Returns:
        (latex_combinado, DDBDMemoResult)
    """
    if len(masses_kg) != 4 or len(deltas_mm) != 4 or len(heights_m) != 4:
        raise ValueError("masses, deltas, heights deben tener 4 elementos cada uno")
    if mu_target < 1.0:
        raise ValueError("mu_target debe ser >= 1.0")
    if T_e_s <= 0:
        raise ValueError("T_e_s debe ser positivo")

    m1, m2, m3, m4 = masses_kg
    d1, d2, d3, d4 = [d / 1000 for d in deltas_mm]  # mm -> m
    h1, h2, h3, h4 = heights_m

    latex_sdof, (delta_d, M_e, H_e) = _ddbd_sdof_equivalent(
        m1, m2, m3, m4, d1, d2, d3, d4, h1, h2, h3, h4,
    )
    latex_xi, xi_eq = _ddbd_xi_eq_rc_frame(mu_target)
    latex_vb, (K_e, V_b) = _ddbd_base_shear(M_e, T_e_s, delta_d)

    full_latex = latex_sdof + "\n\n" + latex_xi + "\n\n" + latex_vb

    return full_latex, DDBDMemoResult(
        delta_d_mm=float(delta_d * 1000),
        Me_t=float(M_e / 1000),
        He_m=float(H_e),
        xi_eq_pct=float(xi_eq * 100),
        Te_s=float(T_e_s),
        Ke_MN_per_m=float(K_e / 1e6),
        Vb_kN=float(V_b / 1e3),
        latex=full_latex,
        notes=[
            f"Delta_d = {delta_d*1000:.0f} mm, M_e = {M_e/1000:.1f} t, H_e = {H_e:.2f} m",
            f"xi_eq = {xi_eq*100:.1f}% (mu = {mu_target})",
            f"V_b = {V_b/1e3:.1f} kN, K_e = {K_e/1e6:.2f} MN/m, T_e = {T_e_s:.3f} s",
        ],
    )
