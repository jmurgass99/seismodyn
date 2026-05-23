"""
Exact closed-form solutions for slender Euler-Bernoulli beams and axial bars
(Chopra Ch.16-17).

For a uniform Euler-Bernoulli beam with flexural stiffness EI and mass per
unit length rho_A, the n-th natural angular frequency is:

    omega_n = (beta_n * L)^2 * sqrt( EI / (rho_A * L^4) )
            = beta_n^2 * sqrt( EI / rho_A )

where the eigenvalues beta_n*L depend on the boundary conditions.

The mode shapes psi_n(x) are also closed-form.
"""
from __future__ import annotations
import numpy as np
from typing import Callable, Tuple, List


def _bn_simply_supported(n):
    """For SS beams beta_n*L = n*pi."""
    return n * np.pi


def _bn_cantilever(n):
    """Cantilever (fixed-free) roots of 1 + cos(beta L) cosh(beta L) = 0.

    First 6 are 1.8751, 4.6941, 7.8548, 10.9955, 14.1372, 17.2788.
    """
    table = np.array([1.8751040687119611,
                      4.6940911329741738,
                      7.8547574382376123,
                      10.9955407348754669,
                      14.1371683910464505,
                      17.2787596573994816])
    if n <= 6:
        return table[n - 1]
    return (n - 0.5) * np.pi  # asymptotic


def _bn_fixed_fixed(n):
    """Fixed-fixed (clamped-clamped) roots of cos(beta L) cosh(beta L) = 1.

    First 6: 4.7300, 7.8532, 10.9956, 14.1372, 17.2788, 20.4204.
    """
    table = np.array([4.7300407448627040,
                      7.8532046240958376,
                      10.9956078380016709,
                      14.1371654912574642,
                      17.2787596139899485,
                      20.4203522446060038])
    if n <= 6:
        return table[n - 1]
    return (n + 0.5) * np.pi


def _bn_free_free(n):
    """Free-free identical to fixed-fixed (rigid body modes excluded)."""
    return _bn_fixed_fixed(n)


_BC_BETA = {
    "simply_supported": _bn_simply_supported,
    "cantilever":       _bn_cantilever,
    "fixed_fixed":      _bn_fixed_fixed,
    "free_free":        _bn_free_free,
}


class ContinuousBeam:
    """
    Uniform Euler-Bernoulli beam with constant EI and rho_A on the full length L.

    Supported boundary conditions:
      - 'simply_supported' (Chopra Sec.16.4)
      - 'cantilever'       (Chopra Sec.16.5)
      - 'fixed_fixed'
      - 'free_free'
    """

    def __init__(self, L: float, EI: float, rho_A: float,
                 boundary: str = "simply_supported"):
        if boundary not in _BC_BETA:
            raise ValueError(f"Unknown boundary {boundary!r}. "
                             f"Use one of {list(_BC_BETA)}.")
        self.L = float(L)
        self.EI = float(EI)
        self.rho_A = float(rho_A)
        self.boundary = boundary

    # ----- Frequencies -----
    def beta_n_L(self, n: int) -> float:
        return _BC_BETA[self.boundary](n)

    def omega_n(self, n: int) -> float:
        bL = self.beta_n_L(n)
        return (bL / self.L) ** 2 * np.sqrt(self.EI / self.rho_A)

    def period_n(self, n: int) -> float:
        return 2 * np.pi / self.omega_n(n)

    def frequency_n_hz(self, n: int) -> float:
        return self.omega_n(n) / (2 * np.pi)

    def frequencies(self, n_modes: int) -> np.ndarray:
        return np.array([self.omega_n(i) for i in range(1, n_modes + 1)])

    # ----- Mode shapes -----
    def mode_shape(self, n: int, x: np.ndarray) -> np.ndarray:
        """Unit-modal-mass-normalised psi_n(x)."""
        x = np.asarray(x, dtype=float)
        beta = self.beta_n_L(n) / self.L
        if self.boundary == "simply_supported":
            phi = np.sin(beta * x)
        elif self.boundary == "cantilever":
            bL = beta * self.L
            sigma = (np.sinh(bL) - np.sin(bL)) / (np.cosh(bL) + np.cos(bL))
            phi = (np.cosh(beta * x) - np.cos(beta * x)
                   - sigma * (np.sinh(beta * x) - np.sin(beta * x)))
        elif self.boundary in ("fixed_fixed", "free_free"):
            bL = beta * self.L
            sigma = (np.cosh(bL) - np.cos(bL)) / (np.sinh(bL) - np.sin(bL))
            phi = (np.cosh(beta * x) - np.cos(beta * x)
                   - sigma * (np.sinh(beta * x) - np.sin(beta * x)))
        else:
            raise NotImplementedError
        # Normalize modal mass = 1: int rho_A psi^2 dx = 1 -> psi /= sqrt(int)
        from scipy.integrate import simpson
        x_fine = np.linspace(0, self.L, 500)
        if self.boundary == "simply_supported":
            phi_fine = np.sin(beta * x_fine)
        elif self.boundary == "cantilever":
            bL = beta * self.L
            sigma = (np.sinh(bL) - np.sin(bL)) / (np.cosh(bL) + np.cos(bL))
            phi_fine = (np.cosh(beta * x_fine) - np.cos(beta * x_fine)
                        - sigma * (np.sinh(beta * x_fine) - np.sin(beta * x_fine)))
        else:
            sigma = (np.cosh(bL) - np.cos(bL)) / (np.sinh(bL) - np.sin(bL))
            phi_fine = (np.cosh(beta * x_fine) - np.cos(beta * x_fine)
                        - sigma * (np.sinh(beta * x_fine) - np.sin(beta * x_fine)))
        m_n = self.rho_A * simpson(phi_fine ** 2, x=x_fine)
        return phi / np.sqrt(m_n)

    def modal_mass(self, n: int) -> float:
        """Modal mass for the un-normalised mode (= 1 if you used mode_shape)."""
        return 1.0

    def modal_stiffness(self, n: int) -> float:
        return float(self.omega_n(n) ** 2)

    # ----- Forced response by modal superposition -----
    def forced_response(self, force_distrib: Callable[[float, float], float],
                        t: np.ndarray, x_eval: np.ndarray,
                        n_modes: int = 5, damping: float = 0.02) -> np.ndarray:
        """
        Forced transient response u(x, t) of the beam under a distributed load
        F(x, t). Uses modal superposition with `n_modes` modes and the Newmark
        SDOF solver.

        Returns u of shape (len(t), len(x_eval)).
        """
        from ..solvers.direct import DirectSolver
        from ..systems.sdof import SDOFSystem
        from scipy.integrate import simpson

        x_int = np.linspace(0, self.L, 200)
        n_t = len(t)
        u = np.zeros((n_t, len(x_eval)))
        for n in range(1, n_modes + 1):
            phi_int = self.mode_shape(n, x_int)
            phi_eval = self.mode_shape(n, x_eval)
            # Generalised force F_n(t) = int rho-less ... actually F is per length
            F_n = np.zeros(n_t)
            for i, ti in enumerate(t):
                F_n[i] = simpson(force_distrib(x_int, ti) * phi_int, x=x_int)
            # Solve modal SDOF with M_n = 1, K_n = omega_n^2
            wn = self.omega_n(n)
            sdof = SDOFSystem(mass=1.0, stiffness=wn ** 2,
                              damping_ratio=damping)
            q, _, _ = DirectSolver.newmark_beta(sdof, t, F_n)
            u += np.outer(q, phi_eval)
        return u


class AxialBar:
    """
    1D axial bar with constant EA and rho_A. The natural frequencies for
    the wave equation rho_A u_tt = EA u_xx are:

      Fixed-free : omega_n = (2n-1)/2 * pi/L * sqrt(EA/rho_A)
      Fixed-fixed: omega_n = n * pi/L * sqrt(EA/rho_A)
    """

    def __init__(self, L: float, EA: float, rho_A: float,
                 boundary: str = "fixed_free"):
        self.L = float(L)
        self.EA = float(EA)
        self.rho_A = float(rho_A)
        if boundary not in ("fixed_free", "fixed_fixed"):
            raise ValueError("boundary must be 'fixed_free' or 'fixed_fixed'")
        self.boundary = boundary

    def omega_n(self, n: int) -> float:
        c = np.sqrt(self.EA / self.rho_A)
        if self.boundary == "fixed_free":
            return (2 * n - 1) * np.pi / (2 * self.L) * c
        return n * np.pi / self.L * c

    def frequencies(self, n_modes: int) -> np.ndarray:
        return np.array([self.omega_n(i) for i in range(1, n_modes + 1)])
