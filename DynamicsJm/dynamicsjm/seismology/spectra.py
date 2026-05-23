import logging

import numpy as np
from ..systems.sdof import SDOFSystem
from ..solvers.direct import DirectSolver
from ..solvers.duhamel import DuhamelSolver
from ..solvers.zoh import zoh_response_spectrum

_log = logging.getLogger("dynamicsjm.spectra")


class ResponseSpectrum:
    @staticmethod
    def compute_pseudo_spectral_acceleration(accel_history: np.ndarray, dt: float, periods: np.ndarray, damping: float = 0.05):
        """
        Computes Pseudo-Spectral Acceleration (PSA) for a given ground acceleration history.
        """
        Sd, Sv, Sa = ResponseSpectrum.compute_spectra(accel_history, dt, periods, damping)
        return Sa

    @staticmethod
    def compute_spectra(accel_history: np.ndarray, dt: float, periods: np.ndarray,
                        damping: float = 0.05, method: str = "zoh"):
        """
        Compute Sd (displacement), Sv (pseudo-velocity) and Sa (pseudo-acceleration)
        spectra for the given accelerogram (m/s^2) and damping ratio.

        method: 'zoh' (default, Zero-Order Hold -- solucion exacta entre
                muestras, opcionalmente JIT con Numba), 'newmark'
                (unconditionally stable, fallback), or 'duhamel'
                (convolution, mas rapido en registros cortos).

        Si ``method="zoh"`` falla por cualquier razon (e.g. NaN, error
        numerico), se hace fallback automatico a Newmark-beta y se emite
        un warning.

        Returns
        -------
        (Sd, Sv, Sa) : arrays of the same length as `periods`.
                       Sd in m, Sv in m/s, Sa in m/s^2.
        """
        periods = np.asarray(periods, dtype=float)

        if method == "zoh":
            try:
                res = zoh_response_spectrum(
                    np.asarray(accel_history, dtype=float),
                    float(dt), periods, damping=damping,
                )
                Sd, Sv, Sa = res["Sd"], res["Sv"], res["Sa"]
                # Sanity check: NaN/Inf triggers fallback
                if np.any(~np.isfinite(Sd)) or np.any(~np.isfinite(Sa)):
                    raise ValueError("ZOH produjo NaN/Inf -- fallback a Newmark")
                return Sd, Sv, Sa
            except Exception as exc:
                _log.warning(
                    "ZOH fallo (%s), cayendo a Newmark-beta como fallback", exc
                )
                method = "newmark"

        Sd = np.zeros_like(periods)
        Sv = np.zeros_like(periods)
        Sa = np.zeros_like(periods)
        t = np.arange(len(accel_history)) * dt
        pga = float(np.max(np.abs(accel_history)))
        F = -accel_history    # since unit mass and base excitation

        for i, T in enumerate(periods):
            if T <= 0:
                Sa[i] = pga
                continue
            wn = 2 * np.pi / T
            system = SDOFSystem(mass=1.0, stiffness=wn ** 2, damping_ratio=damping)
            if method == "duhamel":
                u = DuhamelSolver.solve_sdof(system, t, F)
            else:
                u, _, _ = DirectSolver.newmark_beta(system, t, F)
            u_max = float(np.max(np.abs(u)))
            Sd[i] = u_max
            Sv[i] = u_max * wn
            Sa[i] = u_max * wn ** 2
        return Sd, Sv, Sa

    @staticmethod
    def tripartite_data(Sd, Sv, Sa, periods):
        """Return dict ready for a tripartite (log-log) plot."""
        return {
            "periods": np.asarray(periods),
            "Sd": np.asarray(Sd),
            "Sv": np.asarray(Sv),
            "Sa": np.asarray(Sa),
        }
