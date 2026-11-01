import numpy as np


class BaseIsolator:
    """
    Base class for structural control elements (Kelvin-Voigt default model).
    """
    def __init__(self, k_initial: float, damping_ratio: float):
        self.k_initial = k_initial
        self.damping_ratio = damping_ratio

    def get_force(self, displacement: float, velocity: float) -> float:
        return float(self.k_initial * displacement + 2.0 * self.damping_ratio * self.k_initial * velocity)


class LinearIsolator(BaseIsolator):
    """
    Linear elastic base isolator.
    """
    def get_force(self, displacement: float, velocity: float) -> float:
        return self.k_initial * displacement


class LeadRubberBearing(BaseIsolator):
    """
    Rigorous Lead-Rubber Bearing (LRB) using Bouc-Wen differential formulation
    for the hysteretic component.
    """
    def __init__(
        self,
        k1: float,
        k2: float,
        q_y: float,
        damping_ratio: float,
        alpha_bw: float = 1.0,
        beta_bw: float = 0.5,
        gamma_bw: float = 0.5,
        n_bw: int = 1,
    ):
        super().__init__(k1, damping_ratio)
        self.k1 = k1
        self.k2 = k2
        self.q_y = q_y
        self.d_y = q_y / (k1 - k2) if k1 > k2 else q_y / k1

        self.A = alpha_bw
        self.beta = beta_bw
        self.gamma = gamma_bw
        self.n = n_bw

        self.z = 0.0
        self.last_disp = 0.0

    def get_force(self, displacement: float, velocity: float, dt: float = 0.01) -> float:
        if self.d_y > 0:
            dz_dt = (self.A - (abs(self.z) ** self.n) * (self.gamma * np.sign(velocity * self.z) + self.beta)) * velocity / self.d_y
            self.z += dz_dt * dt

        force_elastic = self.k2 * displacement
        force_hysteretic = (self.k1 - self.k2) * self.d_y * self.z

        self.last_disp = displacement
        return force_elastic + force_hysteretic


def design_lrb(D: float, D_pb: float, t_r: float, G: float = 0.4e6, sig_y_pb: float = 10e6, xi: float = 0.05) -> LeadRubberBearing:
    import math
    A_bearing = math.pi * D ** 2 / 4
    A_pb = math.pi * D_pb ** 2 / 4
    A_rubber = A_bearing - A_pb

    k2 = G * A_rubber / t_r
    q_y = A_pb * sig_y_pb
    k1 = 10.0 * k2

    return LeadRubberBearing(k1=k1, k2=k2, q_y=q_y, damping_ratio=xi)


class TunedMassDamper:
    """
    Passive control system: Tuned Mass Damper (TMD).
    """
    def __init__(self, mass: float, frequency: float, damping_ratio: float):
        self.m = mass
        self.k = mass * (2 * np.pi * frequency) ** 2
        self.c = 2 * damping_ratio * np.sqrt(self.m * self.k)

    def get_force(self, rel_displacement: float, rel_velocity: float) -> float:
        return float(self.k * rel_displacement + self.c * rel_velocity)
