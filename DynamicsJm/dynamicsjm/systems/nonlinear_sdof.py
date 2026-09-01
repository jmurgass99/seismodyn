"""SDOF no lineal bilineal con endurecimiento cinematico.

El backbone que este modulo PROMETE es el bilineal clasico:

    f_s(u) = k*u                              si |u| <= uy = fy/k
    f_s(u) = sign(u) * [fy + alpha*k*(|u| - uy)]   si |u| >  uy

La ley constitutiva se resuelve por RETORNO-MAPEO, que es la formulacion
estandar del bilineal cinematico (ver Simo & Hughes, *Computational
Inelasticity*, cap. 1, plasticidad 1D con endurecimiento cinematico):

    f_s = alpha*k*u + f_b,   con f_b acotada por |f_b| <= (1 - alpha)*fy

y la parte acotada ``f_b`` evolucionando con rigidez ``(1 - alpha)*k``. En la
rama elastica la tangente es ``alpha*k + (1-alpha)*k = k``, y una vez en el
limite es ``alpha*k``: exactamente el backbone prometido, y para ``alpha = 0``
se reduce a elastoplastico perfecto.
"""
import numpy as np
from pydantic import BaseModel, Field, field_validator


class NonlinearSDOF(BaseModel):
    mass: float
    stiffness: float
    damping_ratio: float
    yield_force: float
    post_yield_ratio: float = 0.0
    """Pendiente post-fluencia como fraccion de k.

    0.0 = elastoplastico perfecto; > 0 endurecimiento; < 0 ablandamiento
    (permitido: es lo unico que produce inestabilidad dinamica, y por tanto lo
    unico con lo que un IDA puede hablar de colapso en vez de solo de un limite
    de deriva superado).
    """

    @field_validator("mass", "stiffness", "yield_force")
    @classmethod
    def _positivos(cls, v: float, info) -> float:
        if v <= 0:
            raise ValueError(f"{info.field_name} debe ser > 0; recibido {v}")
        return v

    @field_validator("damping_ratio")
    @classmethod
    def _amortiguamiento(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"damping_ratio no puede ser negativo; recibido {v}")
        return v

    @field_validator("post_yield_ratio")
    @classmethod
    def _alpha(cls, v: float) -> float:
        if not (-1.0 < v < 1.0):
            raise ValueError(
                f"post_yield_ratio debe estar en (-1, 1); recibido {v}. "
                f"Con alpha >= 1 la rama 'post-fluencia' seria mas rigida que "
                f"la elastica y el modelo no tendria sentido."
            )
        return v

    @property
    def yield_displacement(self) -> float:
        """uy = fy/k."""
        return self.yield_force / self.stiffness

    def backbone(self, u):
        """Backbone monotono cerrado, para contrastar contra la integracion."""
        u = np.asarray(u, dtype=float)
        uy, a, k, fy = self.yield_displacement, self.post_yield_ratio, \
            self.stiffness, self.yield_force
        return np.where(
            np.abs(u) <= uy,
            k * u,
            np.sign(u) * (fy + a * k * (np.abs(u) - uy)),
        )

    def solve_newmark_nonlinear(
        self, t: np.ndarray, F: np.ndarray, u0: float = 0, v0: float = 0,
        gamma: float = 0.5, beta: float = 0.25, max_iter: int = 50,
        tol: float = 1e-10,
    ):
        """Newmark-beta con Newton-Raphson sobre la ley bilineal cinematica.

        Devuelve ``(u, v, fs)``.

        Raises
        ------
        RuntimeError
            Si algun paso no converge. Es deliberado: aceptar el ultimo iterado
            de un paso no convergido devuelve un numero plausible sin respaldo,
            y cerca de la inestabilidad dinamica —justo donde vive un IDA— eso
            se confunde con un resultado.
        """
        t = np.asarray(t, dtype=float)
        F = np.asarray(F, dtype=float)
        if t.size < 2:
            raise ValueError("t necesita al menos 2 instantes")
        if F.shape != t.shape:
            raise ValueError(
                f"F y t deben tener la misma forma; F{F.shape} vs t{t.shape}"
            )
        dt = t[1] - t[0]
        if dt <= 0:
            raise ValueError(f"el paso de tiempo debe ser > 0; recibido {dt}")
        paso = np.diff(t)
        if not np.allclose(paso, dt, rtol=1e-9, atol=1e-12):
            raise ValueError(
                "t debe estar uniformemente espaciado: el integrador usa "
                "dt = t[1]-t[0] para todos los pasos"
            )

        m, k = self.mass, self.stiffness
        c = 2 * self.damping_ratio * np.sqrt(k * m)
        fy, alpha = self.yield_force, self.post_yield_ratio

        # Descomposicion del retorno-mapeo: f_s = alpha*k*u + f_b, |f_b| <= cota
        k_b = (1.0 - alpha) * k
        cota = (1.0 - alpha) * fy

        n = len(t)
        u = np.zeros(n)
        v = np.zeros(n)
        a = np.zeros(n)
        fs = np.zeros(n)

        u[0] = u0
        v[0] = v0
        f_b = k_b * u0                       # arranque elastico
        if abs(f_b) > cota:                  # ... salvo que u0 ya plastifique
            f_b = np.sign(f_b) * cota
        fs[0] = alpha * k * u0 + f_b
        a[0] = (F[0] - c * v0 - fs[0]) / m

        a1 = 1 / (beta * dt**2)
        a2 = 1 / (beta * dt)
        a3 = 1 / (2 * beta) - 1
        a4 = gamma / (beta * dt)
        a5 = gamma / beta - 1
        a6 = dt * (gamma / (2 * beta) - 1)

        for i in range(n - 1):
            u_trial = u[i]
            f_b_prev = f_b
            f_s = fs[i]
            convergio = False

            for _ in range(max_iter):
                # Retorno-mapeo desde el estado CONVERGIDO del paso anterior.
                f_b_trial = f_b_prev + k_b * (u_trial - u[i])
                if abs(f_b_trial) > cota:
                    f_b_new = np.sign(f_b_trial) * cota
                    k_t = alpha * k
                else:
                    f_b_new = f_b_trial
                    k_t = k
                f_s = alpha * k * u_trial + f_b_new

                r = (
                    F[i + 1]
                    - m * (a1 * (u_trial - u[i]) - a2 * v[i] - a3 * a[i])
                    - c * (a4 * (u_trial - u[i]) - a5 * v[i] - a6 * a[i])
                    - f_s
                )
                k_eff = k_t + a1 * m + a4 * c
                du = r / k_eff
                u_trial += du

                # Escala de referencia para un criterio adimensional.
                if abs(du) <= tol * max(abs(u_trial), self.yield_displacement):
                    convergio = True
                    break

            if not convergio:
                raise RuntimeError(
                    f"el paso {i + 1} (t = {t[i + 1]:.4f} s) no convergio en "
                    f"{max_iter} iteraciones (|du| = {abs(du):.3e}). No se "
                    f"devuelve el ultimo iterado: no es una solucion."
                )

            u[i + 1] = u_trial
            # Estado plastico CONSISTENTE con el u aceptado.
            f_b_trial = f_b_prev + k_b * (u[i + 1] - u[i])
            f_b = np.sign(f_b_trial) * cota if abs(f_b_trial) > cota else f_b_trial
            fs[i + 1] = alpha * k * u[i + 1] + f_b

            v[i + 1] = a4 * (u[i + 1] - u[i]) - a5 * v[i] - a6 * a[i]
            a[i + 1] = a1 * (u[i + 1] - u[i]) - a2 * v[i] - a3 * a[i]

        return u, v, fs
