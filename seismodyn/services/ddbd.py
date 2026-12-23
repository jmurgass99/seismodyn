"""DDBD — Direct Displacement-Based Design (Priestley & Calvi, 2007).

Procedimiento de 6 pasos para edificios RC regulares:
  1. Perfil de desplazamiento target Δi(z) (drift limit + shape function).
  2. Sistema equivalente SDOF: Δd, Me, He.
  3. Amortiguamiento equivalente ξeq según ductilidad esperada.
  4. Espectro de desplazamiento reducido por ξeq.
  5. Período efectivo Te leyendo Δd en espectro.
  6. Cortante basal Vb = Ke·Δd y distribución a pisos.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("seismodyn.ddbd")


@dataclass(frozen=True)
class DDBDInput:
    """Datos de entrada DDBD para un edificio shear-type RC.

    Atributos:
        n_stories: número de pisos.
        masses: masa por piso (kg), bottom-up, len = n_stories.
        heights: altura acumulada al piso i (m), bottom-up.
        target_drift: deriva objetivo (e.g. 0.02 para 2%).
        mu_target: ductilidad target esperada (típico 2-4 RC).
        Sd_spectrum: callable T (s) → Sd (m) — espectro de desplazamiento (puede
            depender de ξeq via Eurocode reduction Eq. 3.6). Tiene que venir YA reducido
            por ξeq: el procedimiento no lo reduce. Si se da, ag_g, soil_factor, Tc y TD
            no se usan.
        building_type: 'frame' | 'wall' | 'dual' (controla shape function).
        ag_g: aceleración de diseño en roca a_g, en g. Es un dato del emplazamiento; si es
            None se usa 0,30 g y el resultado lleva un AVISO.
        soil_factor: factor de suelo S de EC8 (Tabla 3.2 o 3.3).
        Tc, TD: periodos de esquina del espectro EC8 [s].
    """
    n_stories: int
    masses: tuple[float, ...]
    heights: tuple[float, ...]
    target_drift: float = 0.025
    mu_target: float = 3.0
    Sd_spectrum: object = None  # callable T -> Sd; si None usa EC8 default
    building_type: str = "frame"
    ag_g: float | None = None
    soil_factor: float = 1.0
    Tc: float = 0.6
    TD: float = 2.0


@dataclass(frozen=True)
class DDBDResult:
    """Resultado del procedimiento DDBD."""
    delta_profile: tuple[float, ...]  # Δi(z)
    delta_d: float                    # desp. objetivo SDOF equivalente
    Me: float                         # masa efectiva
    He: float                         # altura efectiva
    xi_eq: float                      # amortiguamiento equivalente
    Te: float                         # período efectivo
    Ke: float                         # rigidez efectiva
    Vb: float                         # cortante basal
    Fi: tuple[float, ...]             # distribución de fuerzas por piso
    notes: list[str] = field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        """Notas que empiezan por AVISO: el diseño no se debe usar sin revisarlas."""
        return [n for n in self.notes if n.startswith("AVISO")]


def _shape_function(z: np.ndarray, H: float, btype: str) -> np.ndarray:
    """Forma δi (δ = 1 en cubierta) según tipo de edificio (Priestley §6).

    Muro y dual son parábolas simplificadas, no el perfil de fluencia + rótula en la base
    de Priestley, que depende de la longitud del muro y de ε_y.
    """
    if btype == "frame":
        n = len(z)
        if n <= 4:
            return z / H
        return (4 / 3) * (z / H) * (1 - z / (4 * H))
    elif btype == "wall":
        return (z / H) ** 2
    elif btype == "dual":
        return 0.5 * (z / H) + 0.5 * (z / H) ** 2
    else:
        return z / H


def _xi_eq_frame(mu: float, *, type_: str = "RC_frame") -> float:
    """Amortiguamiento equivalente Priestley Eq. 3.17a (RC frame)."""
    if type_ == "RC_frame":
        return 0.05 + 0.565 * (mu - 1) / (mu * np.pi)
    if type_ == "RC_wall":
        return 0.05 + 0.444 * (mu - 1) / (mu * np.pi)
    return 0.05


def _eta_damping(xi: float) -> float:
    """Factor de modificación espectral EC8 §3.2.2.2 Eq. 3.6."""
    return max(np.sqrt(10 / (5 + xi * 100)), 0.55)


def _default_ec8_displacement_spectrum(ag: float = 0.30, Tc: float = 0.6,
                                       TD: float = 2.0, xi: float = 0.05):
    """Espectro de desplazamiento EC8 con reducción por ξ."""
    eta = _eta_damping(xi)

    def Sd(T: float) -> float:
        T = max(T, 1e-6)
        if T <= Tc:
            return ag * 9.81 * (T / (2 * np.pi)) ** 2 * 2.5 * eta
        if T <= TD:
            return ag * 9.81 * (T / (2 * np.pi)) ** 2 * 2.5 * eta * (Tc / T)
        # T > T_D: S_e ∝ 1/T², luego S_d = S_e·(T/2π)² es CONSTANTE (meseta de
        # desplazamiento de EC8 entre T_D y T_E). Hasta 2026-11-01 se multiplicaba
        # por (T_D/2π)² en vez de (T/2π)² y S_d decaía como 1/T², de modo que la
        # búsqueda de T_e nunca podía pasar de T_D y el aviso «espectro no contiene
        # la demanda» saltaba con demandas que sí estaban en la meseta.
        return ag * 9.81 * (TD / (2 * np.pi)) ** 2 * 2.5 * eta * (Tc / TD)
    return Sd


def _story_drift_ratios(profile: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Deriva de cada entrepiso, incluido el primero (desde la base)."""
    return np.diff(profile, prepend=0.0) / np.diff(z, prepend=0.0)


def design_ddbd(inp: DDBDInput) -> DDBDResult:
    """Procedimiento DDBD completo."""
    if len(inp.masses) != inp.n_stories or len(inp.heights) != inp.n_stories:
        raise ValueError("len(masses) y len(heights) deben ser n_stories")
    if inp.target_drift <= 0 or inp.target_drift > 0.05:
        raise ValueError(f"target_drift fuera de rango razonable: {inp.target_drift}")
    if inp.mu_target < 1.0:
        raise ValueError(f"mu_target debe ser >= 1: {inp.mu_target}")
    if inp.building_type not in ("frame", "wall", "dual"):
        raise ValueError(f"building_type desconocido: {inp.building_type!r} (frame, wall o dual)")
    z = np.array(inp.heights, dtype=float)
    m = np.array(inp.masses, dtype=float)
    if np.any(np.diff(z, prepend=0.0) <= 0):
        raise ValueError("heights son alturas acumuladas: positivas y crecientes")
    if np.any(m <= 0):
        raise ValueError("masses debe ser positivo en todos los pisos")
    ag_g = 0.30 if inp.ag_g is None else float(inp.ag_g)
    if not (ag_g > 0 and inp.soil_factor > 0 and 0 < inp.Tc <= inp.TD):
        raise ValueError("ag_g y soil_factor deben ser positivos y 0 < Tc <= TD")
    notes: list[str] = []
    H = float(z[-1])

    # PASO 1: Δi = δi·(Δc/δc). El piso crítico es el de mayor deriva de la forma δ, y ahí
    # la deriva de entrepiso vale target_drift. Escalar con Δtop = θ·H solo es correcto
    # para el perfil lineal: con el parabólico la deriva máxima superaba la objetivo.
    delta_shape = _shape_function(z, H, inp.building_type)
    shape_drifts = _story_drift_ratios(delta_shape, z)
    critical = int(np.argmax(shape_drifts))
    if np.allclose(shape_drifts, shape_drifts[0]):
        critical = 0
    delta_profile = inp.target_drift * delta_shape / shape_drifts[critical]
    notes.append(
        f"Paso 1: Δtop = {delta_profile[-1]*1000:.0f} mm, drift target = "
        f"{inp.target_drift*100:.2f}% en el piso {critical + 1}"
    )

    # PASO 2: SDOF equivalente
    sum_mDelta2 = float(np.sum(m * delta_profile ** 2))
    sum_mDelta = float(np.sum(m * delta_profile))
    sum_mDelta_z = float(np.sum(m * delta_profile * z))
    delta_d = sum_mDelta2 / sum_mDelta
    Me = sum_mDelta ** 2 / sum_mDelta2
    He = sum_mDelta_z / sum_mDelta
    notes.append(
        f"Paso 2: Δd = {delta_d*1000:.1f} mm, Me = {Me:.1f} kg, He = {He:.2f} m"
    )

    # PASO 3: amortiguamiento equivalente
    bt = "RC_frame" if inp.building_type == "frame" else "RC_wall"
    xi_eq = _xi_eq_frame(inp.mu_target, type_=bt)
    notes.append(f"Paso 3: ξeq = {xi_eq*100:.1f}% (μ = {inp.mu_target})")

    # PASO 4-5: espectro reducido + Te
    if inp.Sd_spectrum is not None:
        Sd = inp.Sd_spectrum
        notes.append("Paso 4: espectro dado por el usuario; no se reduce aquí por ξeq")
    else:
        Sd = _default_ec8_displacement_spectrum(
            ag=ag_g * inp.soil_factor, Tc=inp.Tc, TD=inp.TD, xi=xi_eq)
        notes.append(
            f"Paso 4: espectro EC8 con a_g = {ag_g:.2f} g, S = {inp.soil_factor:.2f}, "
            f"T_C = {inp.Tc:.2f} s, T_D = {inp.TD:.2f} s"
        )
        if inp.ag_g is None:
            notes.append("AVISO: a_g no indicada; se usa 0,30 g, que no es la del emplazamiento")
    T_search = np.linspace(0.1, 4.0, 4000)
    Sd_vals = np.array([Sd(T) for T in T_search])
    reached = np.flatnonzero(Sd_vals >= delta_d)
    if reached.size == 0:
        # Primer periodo que llega al máximo del espectro (inicio de la meseta).
        idx = int(np.argmax(Sd_vals >= Sd_vals.max() * (1 - 1e-9)))
        Te = float(T_search[idx])
        notes.append(
            f"AVISO: el espectro no llega a Δd (máximo {Sd_vals[idx]*1000:.0f} mm < "
            f"{delta_d*1000:.0f} mm); no hay T_e que cumpla y se toma el inicio de la meseta"
        )
    elif reached[0] == 0:
        Te = float(T_search[0])
        notes.append(f"AVISO: Δd ya se alcanza en T = {Te:.1f} s, el mínimo que se busca")
    else:
        # Primer cruce (el más rígido), interpolado entre dos puntos.
        i = int(reached[0])
        Te = float(np.interp(delta_d, Sd_vals[i - 1:i + 1], T_search[i - 1:i + 1]))
    notes.append(f"Paso 4-5: Te = {Te:.3f} s (Sd[Te] = {Sd(Te)*1000:.1f} mm)")

    # PASO 6: Vb + distribución
    Ke = 4 * np.pi ** 2 * Me / Te ** 2
    Vb = Ke * delta_d
    sum_mD = float(np.sum(m * delta_profile))
    Fi = tuple(float(Vb * m[i] * delta_profile[i] / sum_mD) for i in range(inp.n_stories))
    notes.append(f"Paso 6: Vb = {Vb/1e3:.1f} kN, Ke = {Ke/1e6:.2f} MN/m")

    return DDBDResult(
        delta_profile=tuple(float(d) for d in delta_profile),
        delta_d=float(delta_d), Me=float(Me), He=float(He),
        xi_eq=float(xi_eq), Te=Te, Ke=float(Ke), Vb=float(Vb),
        Fi=Fi, notes=notes,
    )
