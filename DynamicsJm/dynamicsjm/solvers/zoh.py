"""
Zero-Order Hold (ZOH) integrator — solución exacta del SDOF lineal entre
muestras del acelerograma asumiendo aceleración del suelo constante en cada
intervalo ``dt`` (Chopra Ed. 5 §5.2; Nigam & Jennings 1969).

Versión JIT-compilada con Numba si está disponible; cae a Python puro si no.
"""
from __future__ import annotations

import numpy as np

try:  # pragma: no cover — sólo acelera si numba está instalado
    from numba import njit
    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]

        def _wrap(f):
            return f
        return _wrap


@njit(cache=True)
def _zoh_step_response(ag: np.ndarray, dt: float, omega_n: float,
                       zeta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integra ``ü + 2ζω·u̇ + ω²·u = -ag(t)`` con ZOH exacto.

    Solución analítica entre pasos: con ``ag`` constante en ``[t_k, t_k+dt]``,
    la respuesta es la suma de la homogénea amortiguada y la particular
    ``-ag/ω²``. Las constantes C1, C2 se imponen por continuidad de u y u̇.

    Returns:
        u, v, a : desplazamiento relativo, velocidad relativa y aceleración
        total (m, m/s, m/s²) en cada paso.
    """
    n = ag.shape[0]
    u = np.zeros(n)
    v = np.zeros(n)
    a = np.zeros(n)

    if n == 0 or omega_n <= 0.0:
        return u, v, a

    # El rango subamortiguado lo garantiza `_validar_amortiguamiento` en los
    # llamadores publicos: aqui no se satura nada (esto es njit y no puede
    # lanzar un error legible).
    z = zeta
    wd = omega_n * np.sqrt(1.0 - z * z)

    e = np.exp(-z * omega_n * dt)
    s = np.sin(wd * dt)
    c = np.cos(wd * dt)
    inv_w2 = 1.0 / (omega_n * omega_n)

    a[0] = -ag[0]
    for i in range(1, n):
        ag_k = ag[i - 1]
        u_p = -ag_k * inv_w2  # particular constante
        # Constantes de la homogénea consistentes con (u_k, v_k):
        C1 = u[i - 1] - u_p
        C2 = (v[i - 1] + z * omega_n * C1) / wd

        u[i] = u_p + e * (C1 * c + C2 * s)
        v[i] = e * ((-z * omega_n * C1 + wd * C2) * c
                    + (-z * omega_n * C2 - wd * C1) * s)
        a[i] = -2.0 * z * omega_n * v[i] - omega_n * omega_n * u[i] - ag[i]

    return u, v, a


def _validar_amortiguamiento(damping: float) -> float:
    """Rechaza amortiguamientos fuera del rango subamortiguado.

    El nucleo ZOH resuelve la forma SUBAMORTIGUADA (omega_d = omega_n*sqrt(1-z^2))
    y no es valida para z >= 1. Antes, `_zoh_step_response` saturaba en silencio
    con ``z = zeta if zeta < 0.999 else 0.999``: con z = 5 devolvia numeros
    plausibles calculados para z = 0.999, es decir, la respuesta de OTRO sistema.
    Un dato de ingenieria fuera de rango se rechaza, no se sustituye por uno
    creible.
    """
    z = float(damping)
    if not (0.0 <= z < 1.0):
        raise ValueError(
            f"damping = {z} fuera del rango subamortiguado [0, 1). El solver ZOH "
            f"resuelve omega_d = omega_n*sqrt(1-z^2) y no es aplicable a "
            f"amortiguamiento critico o supercritico. Si el caso es real, hace "
            f"falta la formulacion sobreamortiguada, que este modulo no implementa."
        )
    return z


def zoh_sdof(ag: np.ndarray, dt: float, period: float,
             damping: float = 0.05) -> dict[str, np.ndarray]:
    """Resuelve un SDOF excitado por la base mediante ZOH exacto.

    Args:
        ag: acelerograma del suelo (m/s²).
        dt: paso de tiempo del registro (s).
        period: periodo natural del SDOF (s).
        damping: razón de amortiguamiento (default 0.05).

    Returns:
        dict con ``u``, ``v``, ``a`` arrays del mismo largo que ``ag``.
        ``u`` y ``v`` son relativos a la base; ``a`` es la aceleración total.
    """
    if period <= 0:
        raise ValueError("period debe ser > 0")
    if dt <= 0:
        raise ValueError("dt debe ser > 0")
    damping = _validar_amortiguamiento(damping)
    omega_n = 2.0 * np.pi / period
    u, v, a = _zoh_step_response(
        np.ascontiguousarray(ag, dtype=np.float64),
        float(dt), float(omega_n), float(damping),
    )
    return {"u": u, "v": v, "a": a}


def zoh_response_spectrum(ag: np.ndarray, dt: float, periods: np.ndarray,
                          damping: float = 0.05) -> dict[str, np.ndarray]:
    """Calcula Sd, Sv (pseudo) y Sa (pseudo) usando ZOH exacto.

    Apto para generar espectros de respuesta a alta velocidad para
    DynamicsJm Pro (~ms con Numba JIT).
    """
    damping = _validar_amortiguamiento(damping)
    periods = np.asarray(periods, dtype=float)
    Sd = np.zeros_like(periods)
    Sv = np.zeros_like(periods)
    Sa = np.zeros_like(periods)
    pga = float(np.max(np.abs(ag))) if ag.size else 0.0
    ag_c = np.ascontiguousarray(ag, dtype=np.float64)

    for i, T in enumerate(periods):
        if T <= 0:
            Sa[i] = pga
            continue
        omega_n = 2.0 * np.pi / T
        u, _, _ = _zoh_step_response(ag_c, float(dt), float(omega_n),
                                     float(damping))
        u_max = float(np.max(np.abs(u)))
        Sd[i] = u_max
        Sv[i] = u_max * omega_n
        Sa[i] = u_max * omega_n * omega_n
    return {"Sd": Sd, "Sv": Sv, "Sa": Sa, "periods": periods}


__all__ = ["zoh_sdof", "zoh_response_spectrum", "_HAS_NUMBA"]
