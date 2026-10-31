import numpy as np
from pydantic import BaseModel, Field

class SDOFSystem(BaseModel):
    mass: float = Field(..., gt=0, description="Mass of the system (kg or similar)")
    stiffness: float = Field(..., gt=0, description="Stiffness of the system (N/m or similar)")
    damping_ratio: float = Field(0.05, ge=0, description="Damping ratio (zeta)")

    @property
    def omega_n(self) -> float:
        """Natural undamped circular frequency (rad/s)"""
        return np.sqrt(self.stiffness / self.mass)

    @property
    def period_n(self) -> float:
        """Natural undamped period (s)"""
        return 2 * np.pi / self.omega_n

    @property
    def frequency_n(self) -> float:
        """Natural undamped frequency (Hz)"""
        return 1 / self.period_n

    @property
    def omega_d(self) -> float:
        """Damped circular frequency (rad/s)"""
        return self.omega_n * np.sqrt(1 - self.damping_ratio**2)

    @property
    def period_d(self) -> float:
        """Damped period (s)"""
        return 2 * np.pi / self.omega_d

    def free_vibration(self, t: np.ndarray, u0: float = 0, v0: float = 0) -> np.ndarray:
        """
        Calculates free vibration response for given time array t.
        u(t) = exp(-zeta*wn*t) * [u0*cos(wd*t) + (v0 + zeta*wn*u0)/wd * sin(wd*t)]
        """
        wn = self.omega_n
        wd = self.omega_d
        zeta = self.damping_ratio
        
        envelope = np.exp(-zeta * wn * t)
        term1 = u0 * np.cos(wd * t)
        term2 = (v0 + zeta * wn * u0) / wd * np.sin(wd * t)
        
        return envelope * (term1 + term2)
