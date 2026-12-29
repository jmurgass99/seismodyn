"""
Planar Euler-Bernoulli beam-column finite element (Chopra Ch.18-19).

Each element has two nodes with 3 DOF per node (u, v, theta):

    u_local = [ u1, v1, theta1, u2, v2, theta2 ]

Local stiffness K_e (6x6) couples axial + bending:

    [ EA/L     0           0          -EA/L    0          0         ]
    [ 0     12 EI/L^3   6 EI/L^2       0    -12 EI/L^3   6 EI/L^2  ]
    [ 0      6 EI/L^2   4 EI/L         0     -6 EI/L^2   2 EI/L    ]
    [-EA/L    0           0          EA/L    0          0         ]
    [ 0    -12 EI/L^3  -6 EI/L^2       0     12 EI/L^3  -6 EI/L^2 ]
    [ 0      6 EI/L^2   2 EI/L         0     -6 EI/L^2   4 EI/L    ]

Consistent mass matrix (rho A L /420):

see Chopra eq.18.x.x or standard FE references.

FrameAssembler builds the global M, K from element definitions and applies
boundary conditions, returning an MDOFSystem ready for modal/Newmark analysis.
"""
from __future__ import annotations
import numpy as np
from typing import List, Tuple, Sequence

from ..systems.mdof import MDOFSystem


class Beam2DElement:
    """Single 2D Euler-Bernoulli beam-column element."""

    def __init__(self, node_a: int, node_b: int,
                 coord_a: Tuple[float, float], coord_b: Tuple[float, float],
                 E: float, A: float, I: float, rho: float):
        self.a = node_a
        self.b = node_b
        self.xa, self.ya = coord_a
        self.xb, self.yb = coord_b
        self.E = E
        self.A = A
        self.I = I
        self.rho = rho
        dx = self.xb - self.xa
        dy = self.yb - self.ya
        self.L = float(np.hypot(dx, dy))
        if self.L <= 0:
            raise ValueError("Element length must be positive.")
        self.cos = dx / self.L
        self.sin = dy / self.L

    # ----- Local matrices -----
    def K_local(self) -> np.ndarray:
        E, A, I, L = self.E, self.A, self.I, self.L
        k = np.array([
            [ E*A/L,  0,            0,            -E*A/L, 0,            0           ],
            [ 0,     12*E*I/L**3,   6*E*I/L**2,    0,    -12*E*I/L**3,  6*E*I/L**2  ],
            [ 0,      6*E*I/L**2,   4*E*I/L,       0,     -6*E*I/L**2,  2*E*I/L     ],
            [-E*A/L,  0,            0,             E*A/L, 0,            0           ],
            [ 0,    -12*E*I/L**3,  -6*E*I/L**2,    0,     12*E*I/L**3, -6*E*I/L**2  ],
            [ 0,      6*E*I/L**2,   2*E*I/L,       0,     -6*E*I/L**2,  4*E*I/L     ],
        ])
        return k

    def M_local(self, lumped: bool = False) -> np.ndarray:
        rho, A, L = self.rho, self.A, self.L
        if lumped:
            m = rho * A * L
            return np.diag([m/2, m/2, 0, m/2, m/2, 0])
        # consistent mass (Chopra eq. 18.x.x)
        c = rho * A * L / 420.0
        m = c * np.array([
            [140, 0,      0,      70,  0,      0     ],
            [0,   156,    22*L,   0,   54,    -13*L  ],
            [0,   22*L,   4*L*L,  0,   13*L,  -3*L*L ],
            [70,  0,      0,      140, 0,      0     ],
            [0,   54,     13*L,   0,   156,   -22*L  ],
            [0,  -13*L,  -3*L*L,  0,  -22*L,   4*L*L ],
        ])
        return m

    # ----- Transformation -----
    def transformation(self) -> np.ndarray:
        c, s = self.cos, self.sin
        T = np.array([
            [ c, s, 0, 0, 0, 0],
            [-s, c, 0, 0, 0, 0],
            [ 0, 0, 1, 0, 0, 0],
            [ 0, 0, 0, c, s, 0],
            [ 0, 0, 0,-s, c, 0],
            [ 0, 0, 0, 0, 0, 1],
        ])
        return T

    def K_global(self) -> np.ndarray:
        T = self.transformation()
        return T.T @ self.K_local() @ T

    def M_global(self, lumped: bool = False) -> np.ndarray:
        T = self.transformation()
        return T.T @ self.M_local(lumped) @ T

    def dof_indices(self) -> np.ndarray:
        return np.array([3*self.a, 3*self.a+1, 3*self.a+2,
                         3*self.b, 3*self.b+1, 3*self.b+2])


class FrameAssembler:
    """
    Assembler for 2D frames made of Beam2DElements.

    Workflow:
        asm = FrameAssembler()
        asm.add_node(0, (0, 0))
        asm.add_node(1, (0, 3))
        asm.add_element(0, 1, E=..., A=..., I=..., rho=...)
        asm.fix_node(0, dofs=('u','v','rot'))     # fully clamped
        M, K, free_idx = asm.assemble(lumped=False)
        system = asm.to_mdof_system()
    """

    DOF_LABELS = {"u": 0, "v": 1, "rot": 2}

    def __init__(self):
        self.nodes: dict = {}                # id -> (x, y)
        self.elements: List[Beam2DElement] = []
        self.fixed_dofs: List[int] = []
        self.point_masses: List[Tuple[int, str, float]] = []
        # SSI / boundary springs: list of (node_id, dof_label, k)
        self.node_springs: List[Tuple[int, str, float]] = []

    # ---------- Builders ----------
    def add_node(self, node_id: int, coord: Tuple[float, float]):
        self.nodes[int(node_id)] = (float(coord[0]), float(coord[1]))

    def add_element(self, node_a: int, node_b: int,
                    E: float, A: float, I: float, rho: float):
        if node_a not in self.nodes or node_b not in self.nodes:
            raise ValueError("Add both nodes before creating an element.")
        elt = Beam2DElement(node_a, node_b,
                            self.nodes[node_a], self.nodes[node_b],
                            E=E, A=A, I=I, rho=rho)
        self.elements.append(elt)
        return elt

    def fix_node(self, node_id: int, dofs=("u", "v", "rot")):
        for d in dofs:
            if d not in self.DOF_LABELS:
                raise ValueError(f"Unknown DOF label {d!r}.")
            self.fixed_dofs.append(3 * node_id + self.DOF_LABELS[d])

    def add_point_mass(self, node_id: int, dof: str, mass: float):
        if dof not in self.DOF_LABELS:
            raise ValueError(f"Unknown DOF label {dof!r}.")
        self.point_masses.append((int(node_id), dof, float(mass)))

    def add_node_spring(self, node_id: int, dof: str, stiffness: float):
        """
        Add a foundation/soil-structure-interaction spring at a node-DOF.
        Useful for SSI: pass kx, ky, krot computed by FoundationDesignJm.

            asm.add_node_spring(0, 'u',   kx)
            asm.add_node_spring(0, 'v',   ky)
            asm.add_node_spring(0, 'rot', krot)
        """
        if dof not in self.DOF_LABELS:
            raise ValueError(f"Unknown DOF label {dof!r}.")
        if stiffness <= 0:
            raise ValueError("Spring stiffness must be positive.")
        self.node_springs.append((int(node_id), dof, float(stiffness)))

    # ---------- Assembly ----------
    def assemble(self, lumped: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_dof = 3 * len(self.nodes)
        M = np.zeros((n_dof, n_dof))
        K = np.zeros((n_dof, n_dof))
        for elt in self.elements:
            idx = elt.dof_indices()
            M[np.ix_(idx, idx)] += elt.M_global(lumped)
            K[np.ix_(idx, idx)] += elt.K_global()
        # Add point masses
        for node_id, dof, mass in self.point_masses:
            i = 3 * node_id + self.DOF_LABELS[dof]
            M[i, i] += mass
        # Add node springs (SSI)
        for node_id, dof, k_s in self.node_springs:
            i = 3 * node_id + self.DOF_LABELS[dof]
            K[i, i] += k_s
        # Apply BCs by removing constrained DOFs
        all_dofs = np.arange(n_dof)
        free = np.setdiff1d(all_dofs, np.unique(self.fixed_dofs))
        M_r = M[np.ix_(free, free)]
        K_r = K[np.ix_(free, free)]
        return M_r, K_r, free

    def to_mdof_system(self, lumped: bool = False,
                       damping_ratio: float = 0.0) -> MDOFSystem:
        """Build an MDOFSystem with optional Rayleigh damping on the first two modes.

        El vector de influencia vale 1 en los GDL ``u`` y 0 en ``v`` y ``rot``. La masa
        sísmica total es la de los GDL libres: la que va a los apoyos fijos no participa.
        """
        M, K, free = self.assemble(lumped=lumped)
        r = (free % 3 == self.DOF_LABELS["u"]).astype(float)
        # Filter out massless DOFs (e.g. rotations under lumped mass) to avoid
        # singular eigenproblems: condense them out statically.
        diag_M = np.diag(M)
        kept = np.where(diag_M > 1e-12)[0]
        removed = np.where(diag_M <= 1e-12)[0]
        if removed.size > 0:
            from ..methods.condensation import StaticCondensation
            M_r, K_r, _ = StaticCondensation.reduce(M, K, master_dofs=kept.tolist())
            M, K, r = M_r, K_r, r[kept]
        sys = MDOFSystem(mass_matrix=M, stiffness_matrix=K, influence_vector=r)
        if damping_ratio > 0:
            omegas, _ = sys.perform_modal_analysis()
            if omegas.size >= 2:
                sys.compute_rayleigh_damping(damping_ratio, damping_ratio,
                                              omegas[0], omegas[1])
        return sys
