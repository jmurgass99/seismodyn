import numpy as np
from scipy.linalg import eigh
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional

class MDOFSystem(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    mass_matrix: np.ndarray = Field(..., description="Mass matrix (n x n)")
    stiffness_matrix: np.ndarray = Field(..., description="Stiffness matrix (n x n)")
    damping_matrix: Optional[np.ndarray] = Field(None, description="Damping matrix (n x n)")
    influence_vector: Optional[np.ndarray] = Field(
        None,
        description="Desplazamiento de cada GDL para un movimiento unitario de la base (n). "
                    "None = unos (edificio cortante, un GDL lateral por piso).",
    )

    def seismic_influence(self) -> np.ndarray:
        """Vector de influencia sísmico r: 1 en los GDL horizontales, 0 en verticales y giros."""
        n = self.mass_matrix.shape[0]
        if self.influence_vector is None:
            return np.ones(n)
        r = np.asarray(self.influence_vector, dtype=float)
        if r.shape != (n,):
            raise ValueError(f"influence_vector debe tener {n} componentes, tiene {r.shape}.")
        return r

    def require_one_lateral_dof_per_story(self, what: str) -> None:
        """ValueError si el sistema tiene GDL no laterales (pórticos FEM)."""
        if not np.allclose(self.seismic_influence(), 1.0):
            raise ValueError(
                f"{what} supone un GDL lateral por piso (edificio cortante); este sistema tiene "
                "GDL verticales o de giro. Condénsalo antes a los desplazamientos de piso."
            )

    def perform_modal_analysis(self):
        """
        Calculates natural frequencies and mode shapes.
        Returns:
            omegas: Natural circular frequencies (sorted)
            phi: Normalized mode shapes (columns)
        """
        from .. import log_review
        log_review("Iniciando Análisis Modal (Eigenvalue Problem K*phi = w^2*M*phi)")
        
        # Solve generalized eigenvalue problem: K * phi = omega^2 * M * phi
        eigenvalues, phi = eigh(self.stiffness_matrix, self.mass_matrix)
        
        # Eigenvalues are omega^2
        omegas = np.sqrt(np.maximum(eigenvalues, 0))
        
        log_review(f"Frecuencias calculadas: {omegas}")
        
        # Sort results
        idx = np.argsort(omegas)
        omegas = omegas[idx]
        phi = phi[:, idx]
        
        # Normalize phi such that phi.T * M * phi = I (Unit Modal Mass)
        for i in range(phi.shape[1]):
            m_modal = phi[:, i].T @ self.mass_matrix @ phi[:, i]
            phi[:, i] = phi[:, i] / np.sqrt(m_modal)
            
        return omegas, phi

    def compute_rayleigh_damping(self, zeta1: float, zeta2: float, omega1: float, omega2: float):
        """
        Calculates Rayleigh Damping matrix C = a0*M + a1*K
        """
        factors = 2 * (omega1 * omega2) / (omega2**2 - omega1**2) * np.array([
            [omega2, -omega1],
            [-1/omega2, 1/omega1]
        ]) @ np.array([zeta1, zeta2])
        
        a0, a1 = factors
        self.damping_matrix = a0 * self.mass_matrix + a1 * self.stiffness_matrix
        return self.damping_matrix

    def compute_modal_properties(self):
        """
        Calculates all modal properties including participation factors and effective mass.

        Con r el vector de influencia (:meth:`seismic_influence`): Γ_n = φ_nᵀ·M·r,
        M_eff,n = Γ_n² y masa total = rᵀ·M·r, de modo que ΣM_eff,n = masa total.
        """
        omegas, phi = self.perform_modal_analysis()
        
        L = self.seismic_influence()
        
        # Participation factors: Gamma = (phi.T * M * L) / (phi.T * M * phi)
        # Since phi is normalized to M, Gamma = phi.T * M * L
        gammas = phi.T @ self.mass_matrix @ L
        
        # Effective modal mass: Meff = Gamma^2
        meff = gammas**2
        
        # Total mass
        total_mass = float(L @ self.mass_matrix @ L)
        
        return {
            "omegas": omegas,
            "periods": 2 * np.pi / omegas,
            "phi": phi,
            "gammas": gammas,
            "meff": meff,
            "meff_percentage": (meff / total_mass) * 100,
            "total_mass": total_mass
        }

    def _story_stiffnesses(self) -> np.ndarray:
        """Rigideces de entrepiso k_i de un edificio cortante; ValueError si K no lo es."""
        K = np.asarray(self.stiffness_matrix, dtype=float)
        n = K.shape[0]
        k = np.array([-K[i, i - 1] for i in range(1, n)])
        k = np.concatenate([[K[0, 0] - (k[0] if n > 1 else 0.0)], k])
        K_shear = np.diag(k + np.append(k[1:], 0.0)) - np.diag(k[1:], 1) - np.diag(k[1:], -1)
        if np.any(k <= 0) or not np.allclose(K, K_shear, atol=1e-6 * np.max(np.abs(K)), rtol=0):
            raise ValueError(
                "El pushover interno solo vale para edificios cortantes: K tridiagonal con un GDL "
                "lateral por piso, ordenados de abajo arriba y base empotrada."
            )
        return k

    def perform_nonlinear_pushover(self, load_pattern: np.ndarray, story_yield_shears: np.ndarray,
                                   target_drift: float = 0.05, max_steps: int = 1000,
                                   story_heights: Optional[np.ndarray] = None):
        """
        Pushover de un edificio cortante con entrepisos elastoplásticos perfectos.

        Con un patrón de cargas fijo P (normalizado a ΣP = 1) el cortante del piso i es
        V_i = V_base·S_i, con S_i = Σ_{j≥i} P_j. El primer piso que fluye ya forma el
        mecanismo: V_max = min(Vy_i/S_i). Hasta ahí la respuesta es lineal; después la carga
        no puede crecer y el techo avanza a cortante constante, con toda la deformación
        adicional en el piso que fluye. No incluye P-Delta ni endurecimiento.

        Args:
            load_pattern: fuerzas laterales por piso, de abajo arriba (≥ 0; solo cuenta la forma).
            story_yield_shears: cortante de fluencia Vy_i de cada entrepiso [N].
            target_drift: desplazamiento de techo final dividido por la altura total.
            max_steps: número de intervalos de la curva (no limita el desplazamiento alcanzado).
            story_heights: alturas de entrepiso [m]; por defecto 3,0 m cada una.

        Returns:
            dict con ``V_base`` [N] y ``u_roof`` [m] (curva hasta el objetivo),
            ``yield_states`` (pisos en fluencia), ``story_drifts`` (desplazamiento relativo
            final de cada entrepiso [m]; si varios pisos fluyen a la vez, la parte plástica
            se asigna al inferior, porque el reparto es indeterminado) y
            ``mechanism`` (True si se llegó a V_max).
        """
        n = self.mass_matrix.shape[0]
        P = np.asarray(load_pattern, dtype=float)
        Vy = np.asarray(story_yield_shears, dtype=float)
        if len(P) != n or len(Vy) != n:
            raise ValueError("Load pattern and yield shears must match DOF size.")
        if np.any(P < 0) or not np.sum(P) > 0:
            raise ValueError("load_pattern debe ser no negativo y con suma positiva.")
        if not np.all(Vy > 0):
            raise ValueError("story_yield_shears debe ser positivo en todos los pisos.")
        if not target_drift > 0 or int(max_steps) < 1:
            raise ValueError("target_drift y max_steps deben ser positivos.")
        h = np.full(n, 3.0) if story_heights is None else np.asarray(story_heights, dtype=float)
        if h.shape != (n,) or not np.all(h > 0):
            raise ValueError("story_heights debe tener una altura positiva por piso.")
        k = self._story_stiffnesses()

        S = np.cumsum((P / np.sum(P))[::-1])[::-1]           # V_i / V_base
        with np.errstate(divide="ignore"):
            V_yield = np.where(S > 0, Vy / S, np.inf)        # V_base que hace fluir cada piso
        V_max = float(np.min(V_yield))
        K_roof = 1.0 / float(np.sum(S / k))                  # V_base / u_techo elástico
        u_y = V_max / K_roof
        u_target = float(target_drift * np.sum(h))

        u_roof = np.linspace(0.0, u_target, int(max_steps) + 1)
        mechanism = u_y <= u_target
        if mechanism:
            u_roof = np.union1d(u_roof, [u_y])
        V_base = np.minimum(K_roof * u_roof, V_max)

        yielded = (V_yield <= V_max * (1 + 1e-9)) if mechanism else np.zeros(n, dtype=bool)
        drifts = V_base[-1] * S / k
        if mechanism:
            drifts[int(np.argmax(yielded))] += u_target - u_y

        return {
            "V_base": V_base,
            "u_roof": u_roof,
            "yield_states": yielded,
            "story_drifts": drifts,
            "mechanism": bool(mechanism),
        }
