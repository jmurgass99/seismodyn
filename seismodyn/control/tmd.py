"""
Tuned Mass Damper (TMD) — Den Hartog optimal design for an SDOF main system.

A TMD adds an auxiliary mass m_t connected to the main mass m via a spring
k_t and dashpot c_t. The two-DOF system equations of motion in matrix form:

    [m  0 ] u'' + [c+c_t  -c_t] u' + [k+k_t  -k_t] u = F(t)
    [0  m_t]     [-c_t     c_t]     [-k_t     k_t]

Den Hartog (1956) closed-form optima for harmonic excitation:

    f_opt   = 1 / (1 + mu)                            tuning ratio (omega_t/omega_n)
    xi_opt  = sqrt( 3 mu / (8 (1 + mu)^3) )           damping ratio
    mu      = m_t / m                                 mass ratio
"""
from __future__ import annotations
import numpy as np
from ..systems.mdof import MDOFSystem


class TunedMassDamper:
    def __init__(self, main_mass: float, main_stiffness: float,
                 main_damping_ratio: float, mass_ratio: float = 0.02):
        """
        Parameters
        ----------
        main_mass : main system mass m (kg)
        main_stiffness : main system stiffness k (N/m)
        main_damping_ratio : main system damping ratio (zeta_s)
        mass_ratio : mu = m_t / m (typical 1%-5%)
        """
        if mass_ratio <= 0:
            raise ValueError("mass_ratio must be > 0")
        self.m = float(main_mass)
        self.k = float(main_stiffness)
        self.zeta_s = float(main_damping_ratio)
        self.mu = float(mass_ratio)
        self.m_t = self.mu * self.m

        # Den Hartog optimal tuning
        self.f_opt    = 1.0 / (1.0 + self.mu)
        self.zeta_opt = np.sqrt(3 * self.mu / (8 * (1 + self.mu) ** 3))
        self.omega_n  = np.sqrt(self.k / self.m)
        self.omega_t  = self.f_opt * self.omega_n
        self.k_t      = self.m_t * self.omega_t ** 2
        self.c_t      = 2 * self.zeta_opt * self.m_t * self.omega_t

    # ------------------------------------------------------------
    def to_mdof_system(self) -> MDOFSystem:
        """Two-DOF MDOFSystem [u_main, u_TMD] ready for Newmark / modal."""
        c_s = 2 * self.zeta_s * self.m * self.omega_n
        M = np.array([[self.m, 0.0], [0.0, self.m_t]])
        K = np.array([[self.k + self.k_t, -self.k_t],
                      [-self.k_t,           self.k_t]])
        C = np.array([[c_s + self.c_t,    -self.c_t],
                      [-self.c_t,          self.c_t]])
        return MDOFSystem(mass_matrix=M, stiffness_matrix=K, damping_matrix=C)

    # ------------------------------------------------------------
    def dynamic_magnification_with_tmd(self, gamma: np.ndarray) -> np.ndarray:
        """
        Steady-state DAF of main mass at base frequency ratio gamma = Omega/omega_n.
        Closed-form expression (Connor, Structural Motion Control, 2003).
        """
        gamma = np.asarray(gamma, dtype=float)
        mu, f = self.mu, self.f_opt
        zs = self.zeta_s
        zo = self.zeta_opt
        g  = gamma
        # Numerator: |f^2 - g^2 + 2 i zo f g|
        num_re = f**2 - g**2
        num_im = 2 * zo * f * g
        num = np.sqrt(num_re**2 + num_im**2)
        # Denominator: |(f^2 - g^2)(1 - g^2) - mu f^2 g^2 + 2 i zo f g (1 - g^2 - mu g^2)
        #              + 2 i zs g (f^2 - g^2 + 2 i zo f g)|
        # We compute it via complex algebra:
        denom = ((f**2 - g**2) * (1 - g**2) - mu * f**2 * g**2
                 + 2j * zo * f * g * (1 - g**2 - mu * g**2)
                 + 2j * zs * g * (num_re + 1j*num_im))
        return num / np.abs(denom)

    # ------------------------------------------------------------
    def summary(self) -> dict:
        return {
            "mass_ratio_mu": self.mu,
            "TMD_mass_kg":   self.m_t,
            "TMD_stiffness_N_m": self.k_t,
            "TMD_damping_N_s_m": self.c_t,
            "tuning_ratio_f_opt": self.f_opt,
            "TMD_damping_ratio_zeta_opt": self.zeta_opt,
            "main_omega_n_rad_s": self.omega_n,
            "TMD_omega_t_rad_s": self.omega_t,
        }
