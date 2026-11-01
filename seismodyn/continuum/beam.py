"""
Exact closed-form solutions for slender Euler-Bernoulli beams and axial bars
(Chopra Ch.16-17).
"""
from __future__ import annotations
import numpy as np
from typing import Callable, Tuple, List


def _bn_simply_supported(n):
    """For SS beams beta_n*L = n*pi."""
    return n * np.pi


def _bn_cantilever(n):
    """Cantilever (fixed-free) roots of 1 + cos(beta L) cosh(beta L) = 0."""
    table = np.array([1.8751040687119611,
                      4.6940911329741738,
                      7.8547574382376123,
                      10.9955407348754669,
                      14.1371683910464505,
                      17.2787596573994816])
    if n <= 6:
        return table[n - 1]
    return (n - 0.5) * np.pi


def _bn_fixed_fixed(n):
    """Fixed-fixed (clamped-clamped) roots of cos(beta L) cosh(beta L) = 1."""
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


def _bn_fixed_pinned(n):
    """Fixed-pinned (clamped-hinged) roots of tan(beta L) = tanh(beta L)."""
    table = np.array([3.926602312047919,
                      7.068582745628732,
                      10.21017612281303,
                      13.35176877775409,
                      16.49336143134641,
                      19.63495408493621])
    if n <= 6:
        return table[n - 1]
    return (n + 0.25) * np.pi


_BC_BETA = {
    "simply_supported": _bn_simply_supported,
    "cantilever":       _bn_cantilever,
    "fixed_fixed":      _bn_fixed_fixed,
    "free_free":        _bn_free_free,
    "fixed_pinned":     _bn_fixed_pinned,
}


class ContinuousBeam:
    """
    Uniform Euler-Bernoulli beam with constant EI and rho_A on the full length L.

    Supported boundary conditions:
      - 'simply_supported' (Chopra Sec.16.4)
      - 'cantilever'       (Chopra Sec.16.5)
      - 'fixed_fixed'
      - 'free_free'
      - 'fixed_pinned'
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

    def _raw_phi(self, beta: float, x: np.ndarray) -> np.ndarray:
        if self.boundary == "simply_supported":
            return np.sin(beta * x)
        bL = beta * self.L
        if self.boundary == "cantilever":
            sigma = (np.sinh(bL) - np.sin(bL)) / (np.cosh(bL) + np.cos(bL))
        else:
            sigma = (np.cosh(bL) - np.cos(bL)) / (np.sinh(bL) - np.sin(bL))
        return (np.cosh(beta * x) - np.cos(beta * x)
                - sigma * (np.sinh(beta * x) - np.sin(beta * x)))

    def mode_shape(self, n: int, x: np.ndarray) -> np.ndarray:
        """Unit-modal-mass-normalised psi_n(x)."""
        from scipy.integrate import simpson

        x = np.asarray(x, dtype=float)
        beta = self.beta_n_L(n) / self.L
        phi = self._raw_phi(beta, x)
        x_fine = np.linspace(0, self.L, 500)
        phi_fine = self._raw_phi(beta, x_fine)
        m_n = self.rho_A * simpson(phi_fine ** 2, x=x_fine)
        return phi / np.sqrt(m_n)

    def modal_mass(self, n: int) -> float:
        """Modal mass for the normalised mode (= 1)."""
        return 1.0

    def modal_stiffness(self, n: int) -> float:
        return float(self.omega_n(n) ** 2)

    def forced_response(self, force_distrib: Callable[[float, float], float],
                        t: np.ndarray, x_eval: np.ndarray,
                        n_modes: int = 5, damping: float = 0.02) -> np.ndarray:
        """
        Forced transient response u(x, t) of the beam under a distributed load
        F(x, t). Uses modal superposition with `n_modes` modes and the Newmark
        SDOF solver.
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
            F_n = np.zeros(n_t)
            for i, ti in enumerate(t):
                F_n[i] = simpson(force_distrib(x_int, ti) * phi_int, x=x_int)
            wn = self.omega_n(n)
            sdof = SDOFSystem(mass=1.0, stiffness=wn ** 2,
                              damping_ratio=damping)
            q, _, _ = DirectSolver.newmark_beta(sdof, t, F_n)
            u += np.outer(q, phi_eval)
        return u


class AxialBar:
    """
    1D axial bar with constant EA and rho_A.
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
