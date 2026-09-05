"""Bridge dynamicsjm -> foundationdesignjm: pasa reacciones a verificacion fundacion.

Recibe reacciones de soporte de un analisis sismico (envelope de pushover
N2 o time-history) y verifica que la zapata aislada bajo cada apoyo cumpla
capacidad portante.

Cliente foundationdesignjm duck-typed: la geometria y propiedades del suelo
se pasan via dataclass FootingGeometry (no se importa foundationdesignjm).
"""
from __future__ import annotations
import logging
import math
from dataclasses import dataclass, field

log = logging.getLogger("dynamicsjm.foundationdesignjm_bridge")


@dataclass(frozen=True)
class SupportReaction:
    """Reaccion en un apoyo (envelope absoluto del analisis sismico)."""
    support_id: str
    Fz_kN: float           # vertical compresion positiva (kN)
    Fx_kN: float = 0.0     # horizontal X (kN)
    Fy_kN: float = 0.0     # horizontal Y (kN)
    My_kNm: float = 0.0    # momento alrededor de Y (kN.m)
    Mx_kNm: float = 0.0    # momento alrededor de X (kN.m)
    analysis_label: str = ""


@dataclass(frozen=True)
class FootingGeometry:
    """Geometria + suelo de una zapata aislada bajo un soporte."""
    support_id: str         # debe coincidir con SupportReaction.support_id
    B_m: float              # ancho menor (m)
    L_m: float              # largo (m), L >= B
    D_f_m: float            # profundidad cimentacion (m)
    gamma_soil_kN_m3: float
    cohesion_kPa: float
    phi_deg: float
    gamma_R: float = 1.4    # factor parcial resistencia EC7 DA-2


@dataclass
class FootingCheckRow:
    """Resultado de verificacion de una zapata."""
    support_id: str
    F_Ed_kN: float          # solicitacion total (incluye amplificacion por excentricidad)
    R_d_kN: float           # capacidad de diseno
    utilization_ratio: float
    eccentricity_m: float   # e = M / F
    eccentricity_OK: bool   # e/B <= 1/6 (sin tension)
    is_safe: bool
    notes: list[str] = field(default_factory=list)


@dataclass
class FoundationReport:
    n_total: int
    n_safe: int
    n_unsafe: int
    n_eccentricity_violations: int
    rows: list[FootingCheckRow] = field(default_factory=list)
    max_utilization: float = 0.0
    critical_support: str = ""


def _bearing_capacity_drained(B, L, D_f, gamma_soil, c, phi_deg, gamma_R):
    """Capacidad portante drenada Brinch Hansen (replica simplificada de foundationdesignjm)."""
    phi_rad = math.radians(phi_deg)
    if phi_deg < 0.1:
        phi_rad = math.radians(0.1)  # evitar division por cero
    N_q = math.exp(math.pi * math.tan(phi_rad)) * (math.tan(math.pi / 4 + phi_rad / 2)) ** 2
    N_c = (N_q - 1) / math.tan(phi_rad)
    N_gamma = 2 * (N_q - 1) * math.tan(phi_rad)
    s_q = 1 + (B / L) * math.sin(phi_rad)
    s_c = 1 + (B / L) * (N_q / N_c)
    s_gamma = 1 - 0.4 * (B / L)
    d_q = 1 + 2 * math.tan(phi_rad) * (1 - math.sin(phi_rad)) ** 2 * (D_f / B)
    d_c = d_q - (1 - d_q) / (N_c * math.tan(phi_rad))
    q_0 = gamma_soil * D_f
    sigma_ult = (c * N_c * s_c * d_c
                 + q_0 * N_q * s_q * d_q
                 + 0.5 * gamma_soil * B * N_gamma * s_gamma)
    R_ult = sigma_ult * B * L
    return R_ult / gamma_R


def verify_foundations_vs_reactions(footings: list[FootingGeometry], reactions: list[SupportReaction]):
    """Verifica zapatas contra las reacciones del analisis sismico.

    Args:
        footings: iterable[FootingGeometry]
        reactions: iterable[SupportReaction]

    Returns:
        FoundationReport con rows por zapata + resumen.

    Raises:
        ValueError si geometria invalida o support_id sin geometria asociada.
    """
    footings = list(footings)
    reactions = list(reactions)
    if not footings:
        raise ValueError("footings no puede estar vacio")
    if not reactions:
        raise ValueError("reactions no puede estar vacio")

    foot_by_id = {f.support_id: f for f in footings}
    if len(foot_by_id) != len(footings):
        raise ValueError("support_id duplicado en footings")

    report = FoundationReport(n_total=0, n_safe=0, n_unsafe=0, n_eccentricity_violations=0)

    for r in reactions:
        foot = foot_by_id.get(r.support_id)
        if foot is None:
            raise ValueError(f"reaction support_id='{r.support_id}' sin geometria asociada")
        if foot.L_m < foot.B_m:
            raise ValueError(f"footing {foot.support_id}: L < B")

        # Excentricidad por momento (Meyerhof): e = M/F
        e = abs(r.My_kNm) / r.Fz_kN if r.Fz_kN > 0 else 0.0
        e_OK = (e / foot.B_m) <= (1.0 / 6.0) if foot.B_m > 0 else False

        # B efectivo Meyerhof si excentricidad significativa
        B_eff = max(foot.B_m - 2 * e, 1e-3)

        R_d = _bearing_capacity_drained(
            B_eff, foot.L_m, foot.D_f_m, foot.gamma_soil_kN_m3,
            foot.cohesion_kPa, foot.phi_deg, foot.gamma_R,
        )

        util = r.Fz_kN / R_d if R_d > 0 else float("inf")
        is_safe = util <= 1.0 and e_OK

        row = FootingCheckRow(
            support_id=r.support_id,
            F_Ed_kN=r.Fz_kN,
            R_d_kN=R_d,
            utilization_ratio=util,
            eccentricity_m=e,
            eccentricity_OK=e_OK,
            is_safe=is_safe,
            notes=[
                f"e = {e*1000:.0f} mm ({'OK e/B<=1/6' if e_OK else 'AVISO e/B>1/6 hay tension'})",
                f"B_eff = {B_eff:.2f} m (B = {foot.B_m:.2f}, B - 2e = {foot.B_m - 2*e:.2f})",
                f"R_d = {R_d:.1f} kN, F_Ed = {r.Fz_kN:.1f} kN, util = {util*100:.1f}%",
            ],
        )
        report.rows.append(row)
        report.n_total += 1
        if is_safe:
            report.n_safe += 1
        else:
            report.n_unsafe += 1
        if not e_OK:
            report.n_eccentricity_violations += 1
        if util > report.max_utilization:
            report.max_utilization = util
            report.critical_support = r.support_id

    log.info(
        "verify_foundations: %d/%d safe (max util %.2f en %s)",
        report.n_safe, report.n_total, report.max_utilization, report.critical_support,
    )
    return report
