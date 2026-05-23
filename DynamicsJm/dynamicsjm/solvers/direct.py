import numpy as np
from scipy.integrate import solve_ivp
from ..systems.sdof import SDOFSystem

class DirectSolver:
    @staticmethod
    def solve_ivp_sdof(system: SDOFSystem, t: np.ndarray, force_func, u0: float = 0, v0: float = 0):
        """
        Solves SDOF equation using Scipy's solve_ivp.
        m*u'' + c*u' + k*u = F(t)
        """
        m, k = system.mass, system.stiffness
        wn = system.omega_n
        zeta = system.damping_ratio
        
        def derivatives(t_val, y):
            u, v = y
            F = force_func(t_val)
            # a = F/m - 2*zeta*wn*v - wn^2*u
            a = F/m - 2*zeta*wn*v - (k/m)*u
            return [v, a]

        sol = solve_ivp(
            fun=derivatives,
            t_span=[t[0], t[-1]],
            y0=[u0, v0],
            t_eval=t,
            method='RK45'
        )
        return sol.y[0], sol.y[1] # displacement, velocity

    @staticmethod
    def newmark_beta(system: SDOFSystem, t: np.ndarray, F: np.ndarray, u0: float = 0, v0: float = 0, gamma: float = 0.5, beta: float = 0.25):
        """
        Linear Newmark-Beta method for SDOF.
        Default beta=0.25, gamma=0.5 (Average Acceleration Method - Unconditionally stable)
        """
        dt = t[1] - t[0]
        m, k = system.mass, system.stiffness
        c = 2 * system.damping_ratio * system.omega_n * m
        
        n = len(t)
        u = np.zeros(n)
        v = np.zeros(n)
        a = np.zeros(n)
        
        u[0] = u0
        v[0] = v0
        a[0] = (F[0] - c*v0 - k*u0) / m
        
        # Constants for Newmark
        a1 = 1 / (beta * dt**2)
        a2 = 1 / (beta * dt)
        a3 = 1 / (2 * beta) - 1
        a4 = gamma / (beta * dt)
        a5 = gamma / beta - 1
        a6 = dt * (gamma / (2 * beta) - 1)
        
        k_hat = k + a1 * m + a4 * c
        
        for i in range(n - 1):
            f_hat = F[i+1] + m*(a1*u[i] + a2*v[i] + a3*a[i]) + c*(a4*u[i] + a5*v[i] + a6*a[i])
            u[i+1] = f_hat / k_hat
            v[i+1] = a4 * (u[i+1] - u[i]) - a5 * v[i] - a6 * a[i]
            a[i+1] = a1 * (u[i+1] - u[i]) - a2 * v[i] - a3 * a[i]
            
        return u, v, a

    @staticmethod
    def wilson_theta_sdof(system: SDOFSystem, t: np.ndarray, F: np.ndarray,
                          u0: float = 0, v0: float = 0, theta: float = 1.4):
        """
        Wilson-theta integrator for SDOF. Unconditionally stable for theta >= 1.37.
        Acts like a Newmark with linear acceleration applied over a stretched
        time step theta*dt, then projects back to dt.
        See Chopra, Sec. 5.4 (3rd/4th ed.).
        """
        dt = t[1] - t[0]
        m, k = system.mass, system.stiffness
        c = 2 * system.damping_ratio * system.omega_n * m
        n = len(t)
        u = np.zeros(n); v = np.zeros(n); a = np.zeros(n)
        u[0] = u0; v[0] = v0
        a[0] = (F[0] - c*v0 - k*u0) / m

        th_dt = theta * dt
        k_hat = k + 6.0/(th_dt**2) * m + 3.0/th_dt * c
        for i in range(n - 1):
            F_theta = F[i] + theta * (F[i+1] - F[i])
            f_hat = F_theta + m*(6.0/(th_dt**2)*u[i] + 6.0/th_dt*v[i] + 2.0*a[i]) \
                            + c*(3.0/th_dt*u[i] + 2.0*v[i] + th_dt/2.0*a[i])
            u_theta = f_hat / k_hat
            a_theta = 6.0/(th_dt**2)*(u_theta - u[i]) - 6.0/th_dt*v[i] - 2.0*a[i]
            a[i+1] = a[i] + (a_theta - a[i]) / theta
            v[i+1] = v[i] + 0.5 * dt * (a[i] + a[i+1])
            u[i+1] = u[i] + dt * v[i] + dt**2 / 6.0 * (2*a[i] + a[i+1])
        return u, v, a

    @staticmethod
    def hht_alpha_mdof(system, t: np.ndarray, F: np.ndarray,
                      u0: np.ndarray = None, v0: np.ndarray = None,
                      alpha: float = -0.1):
        """
        HHT-alpha (Hilber-Hughes-Taylor) for MDOF. Provides numerical damping
        of high-frequency modes while remaining 2nd-order accurate and
        unconditionally stable for -1/3 <= alpha <= 0.
        """
        if not (-1.0/3.0 <= alpha <= 0):
            raise ValueError("HHT-alpha requires -1/3 <= alpha <= 0.")
        beta  = (1 - alpha) ** 2 / 4.0
        gamma = 0.5 - alpha
        dt = t[1] - t[0]
        M = system.mass_matrix
        K = system.stiffness_matrix
        C = system.damping_matrix if system.damping_matrix is not None else np.zeros_like(M)
        n_dof = M.shape[0]
        n_steps = len(t)
        if u0 is None: u0 = np.zeros(n_dof)
        if v0 is None: v0 = np.zeros(n_dof)

        u = np.zeros((n_steps, n_dof))
        v = np.zeros((n_steps, n_dof))
        a = np.zeros((n_steps, n_dof))
        u[0] = u0; v[0] = v0
        a[0] = np.linalg.solve(M, F[0] - C @ v0 - K @ u0)

        K_eff = M / (beta*dt**2) + (1+alpha)*gamma/(beta*dt) * C + (1+alpha)*K
        for i in range(n_steps - 1):
            F_bar = (1+alpha) * F[i+1] - alpha * F[i]
            rhs = F_bar \
                  + M @ (u[i]/(beta*dt**2) + v[i]/(beta*dt) + (1/(2*beta) - 1)*a[i]) \
                  + C @ ((1+alpha)*gamma/(beta*dt) * u[i]
                         + ((1+alpha)*gamma/beta - 1) * v[i]
                         + dt*((1+alpha)*(gamma/(2*beta) - 1)) * a[i]) \
                  + alpha * K @ u[i]
            u[i+1] = np.linalg.solve(K_eff, rhs)
            a[i+1] = (u[i+1] - u[i] - dt*v[i]) / (beta*dt**2) - (1/(2*beta) - 1)*a[i]
            v[i+1] = v[i] + dt*((1 - gamma)*a[i] + gamma*a[i+1])
        return u, v, a

    @staticmethod
    def central_differences(system: SDOFSystem, t: np.ndarray, F: np.ndarray,
                            u0: float = 0, v0: float = 0):
        """
        Explicit Central-Differences scheme (conditionally stable, dt < T/pi).
        See Chopra, Sec. 5.3.
        """
        dt = t[1] - t[0]
        m, k = system.mass, system.stiffness
        c = 2 * system.damping_ratio * system.omega_n * m
        # Stability check
        T = system.period_n
        if dt > T / np.pi:
            from .. import log_review
            log_review(f"WARNING central differences: dt={dt:.4f}s > T/pi={T/np.pi:.4f}s")
        n = len(t)
        u = np.zeros(n)
        u[0] = u0
        a0 = (F[0] - c * v0 - k * u0) / m
        u_prev = u0 - dt * v0 + 0.5 * dt ** 2 * a0
        khat = m / dt ** 2 + c / (2 * dt)
        A = m / dt ** 2 - c / (2 * dt)
        B = k - 2 * m / dt ** 2
        for i in range(n - 1):
            u_prev_val = u_prev if i == 0 else u[i - 1]
            p_hat = F[i] - A * u_prev_val - B * u[i]
            u[i + 1] = p_hat / khat
        v = np.gradient(u, dt)
        a = np.gradient(v, dt)
        return u, v, a

    @staticmethod
    def solve_mdof_newmark(system, t: np.ndarray, F: np.ndarray, u0: np.ndarray = None, v0: np.ndarray = None, gamma: float = 0.5, beta: float = 0.25, dampers=None):
        """
        Newmark-Beta method for MDOF systems.
        F: Force matrix (n_time_steps x n_dof)

        Parámetros opcionales:
            dampers: lista de ``ViscousDamper`` (analysis.dampers). Si se
                proporciona, su fuerza interna se evalúa con la velocidad
                del paso anterior (esquema lineal-equivalente, exacto para
                gamma=1 y muy preciso para gamma=0.5 con dt pequeño) y se
                resta del vector de fuerzas externas del paso siguiente.
                Si es ``None`` o vacío, no hay overhead.
        """
        dt = t[1] - t[0]
        M = system.mass_matrix
        K = system.stiffness_matrix
        C = system.damping_matrix

        n_dof = M.shape[0]
        n_steps = len(t)

        if u0 is None: u0 = np.zeros(n_dof)
        if v0 is None: v0 = np.zeros(n_dof)
        if C is None: C = np.zeros_like(M) # Undamped

        u = np.zeros((n_steps, n_dof))
        v = np.zeros((n_steps, n_dof))
        a = np.zeros((n_steps, n_dof))

        u[0] = u0
        v[0] = v0
        # a0 = M^-1 * (F0 - C*v0 - K*u0)
        a[0] = np.linalg.solve(M, F[0] - C @ v0 - K @ u0)

        # Constants
        a1 = 1 / (beta * dt**2)
        a2 = 1 / (beta * dt)
        a3 = 1 / (2 * beta) - 1
        a4 = gamma / (beta * dt)
        a5 = gamma / beta - 1
        a6 = dt * (gamma / (2 * beta) - 1)

        K_hat = K + a1 * M + a4 * C

        # Import lazy para evitar ciclos.
        if dampers:
            from ..analysis.dampers import assemble_damper_forces
            _assemble = assemble_damper_forces
        else:
            _assemble = None

        for i in range(n_steps - 1):
            F_ext = F[i+1]
            if _assemble is not None:
                # Fuerza interna del damper evaluada con velocidad del paso
                # anterior (lineal-equivalente). assemble_damper_forces
                # devuelve un vector con signo ya correcto para sumar al
                # lado interno; lo restamos del lado externo.
                F_damp = _assemble(dampers, v[i])
                F_ext = F_ext - F_damp
            f_hat = F_ext + M @ (a1*u[i] + a2*v[i] + a3*a[i]) + C @ (a4*u[i] + a5*v[i] + a6*a[i])
            u[i+1] = np.linalg.solve(K_hat, f_hat)
            v[i+1] = a4 * (u[i+1] - u[i]) - a5 * v[i] - a6 * a[i]
            a[i+1] = a1 * (u[i+1] - u[i]) - a2 * v[i] - a3 * a[i]

        return u, v, a


def solve_mdof_newmark(system, t: np.ndarray, F: np.ndarray, *,
                        u0: np.ndarray = None, v0: np.ndarray = None,
                        gamma: float = 0.5, beta: float = 0.25,
                        dampers=None) -> dict:
    """Wrapper a nivel de módulo que devuelve un dict ``{u, v, a}``.

    Pensado para los tests/servicios que prefieren un dict explícito sobre
    una tupla. Internamente delega en :meth:`DirectSolver.solve_mdof_newmark`.
    """
    u, v, a = DirectSolver.solve_mdof_newmark(
        system, t, F, u0=u0, v0=v0, gamma=gamma, beta=beta, dampers=dampers
    )
    return {"u": u, "v": v, "a": a}
