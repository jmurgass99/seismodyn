"""
Three-layer structural representation (Semantic -> Components -> Discrete Mesh)
with explicit ``GeometryMapping`` (``point_to_nodes`` and ``line_to_elements``)
and linear/Rayleigh Newmark-beta earthquake frame solver.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple
import math
import numpy as np

from .beam2d import Beam2DElement


@dataclass
class GeometryMapping:
    """Explicit mapping between semantic geometry and discrete FE mesh."""

    point_to_nodes: Dict[int, int] = field(default_factory=dict)
    line_to_elements: Dict[int, List[int]] = field(default_factory=dict)
    nodes: List[Tuple[float, float, float]] = field(default_factory=list)
    elements: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class SemanticFrameModel:
    """Semantic 2D/3D frame definition independent of mesh discretization."""

    points: Dict[int, Tuple[float, float, float]]
    lines: Dict[int, Tuple[int, int]]
    supports: Dict[int, Tuple[bool, bool, bool]] = field(default_factory=dict)
    nodal_masses_kg: Dict[int, float] = field(default_factory=dict)
    line_props: Dict[int, Dict[str, float]] = field(default_factory=dict)
    divisions: int = 5


def build_semantic_mesh(model: SemanticFrameModel) -> GeometryMapping:
    """Subdivide semantic lines into ``model.divisions`` finite elements while
    preserving ``point_to_nodes`` and ``line_to_elements`` mappings.
    """
    n_div = max(1, int(model.divisions))
    point_to_nodes: Dict[int, int] = {}
    line_to_elements: Dict[int, List[int]] = {}
    nodes: List[Tuple[float, float, float]] = []
    elements: List[Tuple[int, int]] = []

    for pt_id in sorted(model.points.keys()):
        coord = model.points[pt_id]
        point_to_nodes[pt_id] = len(nodes)
        nodes.append((float(coord[0]), float(coord[1]), float(coord[2])))

    for line_id in sorted(model.lines.keys()):
        p1, p2 = model.lines[line_id]
        n1 = point_to_nodes[p1]
        n2 = point_to_nodes[p2]
        c1 = nodes[n1]
        c2 = nodes[n2]

        chain_nodes: List[int] = [n1]
        for k in range(1, n_div):
            t = k / float(n_div)
            interp = (
                c1[0] + t * (c2[0] - c1[0]),
                c1[1] + t * (c2[1] - c1[1]),
                c1[2] + t * (c2[2] - c1[2]),
            )
            chain_nodes.append(len(nodes))
            nodes.append(interp)
        chain_nodes.append(n2)

        elem_ids: List[int] = []
        for k in range(n_div):
            elem_idx = len(elements)
            elements.append((chain_nodes[k], chain_nodes[k + 1]))
            elem_ids.append(elem_idx)
        line_to_elements[line_id] = elem_ids

    return GeometryMapping(
        point_to_nodes=point_to_nodes,
        line_to_elements=line_to_elements,
        nodes=nodes,
        elements=elements,
    )


def solve_frame_earthquake_newmark(
    model: SemanticFrameModel,
    ground_accel_m_s2: Sequence[float],
    dt: float,
    damping_ratio: float = 0.05,
    beta: float = 0.25,
    gamma: float = 0.50,
) -> Dict[str, object]:
    """Assemble the subdivided 2D frame (in the X-Z plane) using ``GeometryMapping``
    and integrate the relative dynamic equilibrium equation:

        M a(t) + C v(t) + K u(t) = -M r_x a_g(t)

    via unconditionally stable constant-average-acceleration Newmark-beta
    (``beta = 0.25, gamma = 0.50``) with Rayleigh damping ``C = a0 M + a1 K``.
    """
    mapping = build_semantic_mesh(model)
    n_nodes = len(mapping.nodes)
    n_dof = 3 * n_nodes  # Planar (ux, uz, ry) per node

    K = np.zeros((n_dof, n_dof), dtype=float)
    M = np.zeros((n_dof, n_dof), dtype=float)

    default_prop = {
        "E": 32.836e9,      # Pa (C30 concrete)
        "A": 0.0625,        # m^2 (250x250 mm)
        "I": 3.2552e-4,     # m^4
        "rho": 2500.0,      # kg/m^3
        "M_cap": 120e3,     # N*m nominal flexural capacity
    }

    elem_objects: List[Beam2DElement] = []
    elem_line_id: List[int] = []

    for line_id, elem_indices in mapping.line_to_elements.items():
        p = {**default_prop, **model.line_props.get(line_id, {})}
        for e_idx in elem_indices:
            na, nb = mapping.elements[e_idx]
            ca = (mapping.nodes[na][0], mapping.nodes[na][2])  # (x, z)
            cb = (mapping.nodes[nb][0], mapping.nodes[nb][2])
            be = Beam2DElement(
                na, nb, ca, cb, E=p["E"], A=p["A"], I=p["I"], rho=p["rho"]
            )
            elem_objects.append(be)
            elem_line_id.append(line_id)
            idx = be.dof_indices()
            K[np.ix_(idx, idx)] += be.K_global()
            M[np.ix_(idx, idx)] += be.M_global(lumped=True)

    # Map semantic point masses via point_to_nodes
    for pt_id, mass_kg in model.nodal_masses_kg.items():
        if pt_id in mapping.point_to_nodes:
            n_idx = mapping.point_to_nodes[pt_id]
            M[3 * n_idx, 3 * n_idx] += float(mass_kg)
            M[3 * n_idx + 1, 3 * n_idx + 1] += float(mass_kg)

    # Small rotational inertia regularization to prevent zero-diagonal on rotational DOFs
    for i in range(n_nodes):
        if M[3 * i + 2, 3 * i + 2] < 1e-6:
            M[3 * i + 2, 3 * i + 2] = 1e-3

    # Map semantic point supports via point_to_nodes
    fixed_dofs: List[int] = []
    for pt_id, flags in model.supports.items():
        if pt_id in mapping.point_to_nodes:
            n_idx = mapping.point_to_nodes[pt_id]
            if flags[0]:
                fixed_dofs.append(3 * n_idx)
            if flags[1]:
                fixed_dofs.append(3 * n_idx + 1)
            if flags[2]:
                fixed_dofs.append(3 * n_idx + 2)

    all_dofs = np.arange(n_dof)
    free = np.setdiff1d(all_dofs, np.unique(fixed_dofs))

    M_ff = M[np.ix_(free, free)]
    K_ff = K[np.ix_(free, free)]

    # Estimate first two natural frequencies for Rayleigh damping
    zeta = max(0.0, float(damping_ratio))
    try:
        m_diag = np.maximum(np.diag(M_ff), 1e-9)
        inv_sqrt_m = np.diag(1.0 / np.sqrt(m_diag))
        sym_k = inv_sqrt_m @ K_ff @ inv_sqrt_m
        eigvals = np.linalg.eigvalsh(sym_k)
        pos_eig = np.sort(eigvals[eigvals > 1e-6])
        w1 = float(np.sqrt(pos_eig[0])) if pos_eig.size >= 1 else 6.28
        w2 = float(np.sqrt(pos_eig[min(1, pos_eig.size - 1)])) if pos_eig.size >= 1 else 18.85
        if abs(w1 - w2) < 1e-6:
            w2 = 3.0 * w1
    except Exception:
        w1, w2 = 6.28, 18.85

    a0 = 2.0 * zeta * w1 * w2 / (w1 + w2)
    a1 = 2.0 * zeta / (w1 + w2)
    C_ff = a0 * M_ff + a1 * K_ff

    ag = np.asarray(ground_accel_m_s2, dtype=float)
    n_steps = int(ag.size)
    dt_f = float(dt)

    # Influence vector r_x on all DOFs (1 on ux, 0 on uz/ry)
    r_x = np.zeros(n_dof, dtype=float)
    r_x[0::3] = 1.0
    r_f = r_x[free]
    m_rx = M_ff @ r_f

    # Newmark-beta integration constants
    c0 = 1.0 / (beta * dt_f * dt_f)
    c1 = gamma / (beta * dt_f)
    c2 = 1.0 / (beta * dt_f)
    c3 = 1.0 / (2.0 * beta) - 1.0
    c4 = (gamma / beta) - 1.0
    c5 = dt_f * ((gamma / (2.0 * beta)) - 1.0)

    K_eff = K_ff + c0 * M_ff + c1 * C_ff
    K_eff_inv = np.linalg.inv(K_eff)

    u_f = np.zeros(free.size, dtype=float)
    v_f = np.zeros(free.size, dtype=float)
    a_f = np.linalg.solve(M_ff, -m_rx * ag[0]) if n_steps > 0 else np.zeros(free.size)

    orig_flat: List[float] = []
    for nx, ny, nz in mapping.nodes:
        orig_flat.extend([nx, ny, nz])
    orig_arr = np.asarray(orig_flat, dtype=float)

    # Identify top-most node for roof displacement tracking
    top_node_idx = max(range(n_nodes), key=lambda i: mapping.nodes[i][2])

    frames: List[List[float]] = []
    times: List[float] = []
    top_ux: List[float] = []
    base_shear_kN: List[float] = []
    peak_elem_moment = np.zeros(len(elem_objects), dtype=float)

    for step in range(n_steps):
        if step > 0:
            p_eff = (
                -m_rx * ag[step]
                + M_ff @ (c0 * u_f + c2 * v_f + c3 * a_f)
                + C_ff @ (c1 * u_f + c4 * v_f + c5 * a_f)
            )
            u_next = K_eff_inv @ p_eff
            a_next = c0 * (u_next - u_f) - c2 * v_f - c3 * a_f
            v_next = v_f + dt_f * ((1.0 - gamma) * a_f + gamma * a_next)
            u_f, v_f, a_f = u_next, v_next, a_next

        u_full = np.zeros(n_dof, dtype=float)
        u_full[free] = u_f

        pos = orig_arr.copy()
        pos[0::3] += u_full[0::3]  # X displacement
        pos[2::3] += u_full[1::3]  # Z vertical displacement

        frames.append([round(float(x), 6) for x in pos])
        times.append(round(step * dt_f, 5))
        top_ux.append(round(float(u_full[3 * top_node_idx]), 6))

        # Base shear V_b = sum of horizontal reactions at supported nodes [kN]
        f_elastic = K @ u_full
        vb_n = sum(float(f_elastic[3 * mapping.point_to_nodes[pt]]) for pt in model.supports if pt in mapping.point_to_nodes)
        base_shear_kN.append(round(vb_n / 1000.0, 4))

        for e_i, be in enumerate(elem_objects):
            u_e = u_full[be.dof_indices()]
            f_loc = be.K_local() @ (be.transformation() @ u_e)
            m_max = max(abs(float(f_loc[2])), abs(float(f_loc[5])))
            if m_max > peak_elem_moment[e_i]:
                peak_elem_moment[e_i] = m_max

    # Aggregate peak utilization per semantic line via line_to_elements
    line_utilization: Dict[int, float] = {}
    for line_id, elem_indices in mapping.line_to_elements.items():
        m_cap = float(model.line_props.get(line_id, {}).get("M_cap", default_prop["M_cap"]))
        max_m = max((float(peak_elem_moment[idx]) for idx in elem_indices), default=0.0)
        line_utilization[line_id] = round(max_m / max(m_cap, 1.0), 4)

    return {
        "nodes": [list(c) for c in mapping.nodes],
        "elements": [list(e) for e in mapping.elements],
        "geometry_mapping": {
            "point_to_nodes": mapping.point_to_nodes,
            "line_to_elements": mapping.line_to_elements,
        },
        "fundamental_period_s": round(2.0 * math.pi / max(w1, 1e-6), 4),
        "times": times,
        "frames": frames,
        "top_ux_m": top_ux,
        "base_shear_kN": base_shear_kN,
        "line_utilization": line_utilization,
    }
