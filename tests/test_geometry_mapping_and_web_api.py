from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from seismodyn.api.app import app
from seismodyn.fem import (
    SemanticFrameModel,
    build_semantic_mesh,
    solve_frame_earthquake_newmark,
)


def test_semantic_mesh_geometry_mapping_invariance():
    model = SemanticFrameModel(
        points={
            1: (2.5, 0.0, 0.0),
            2: (7.5, 0.0, 0.0),
            3: (2.5, 0.0, 3.0),
            4: (7.5, 0.0, 3.0),
        },
        lines={
            1: (1, 3),
            2: (2, 4),
            3: (3, 4),
        },
        supports={1: (True, True, True), 2: (True, True, True)},
        nodal_masses_kg={3: 7650.0, 4: 7650.0},
        divisions=5,
    )
    mapping = build_semantic_mesh(model)
    # 4 semantic points + 3 lines * 4 interior nodes = 16 nodes, 15 elements
    assert len(mapping.nodes) == 16
    assert len(mapping.elements) == 15
    assert set(mapping.point_to_nodes.keys()) == {1, 2, 3, 4}
    assert len(mapping.line_to_elements[1]) == 5
    assert len(mapping.line_to_elements[2]) == 5
    assert len(mapping.line_to_elements[3]) == 5


def test_solve_frame_earthquake_newmark_and_fastapi_endpoint():
    client = TestClient(app)
    resp = client.post(
        "/api/dynamics/frame-earthquake",
        json={
            "divisions": 3,
            "dt": 0.02,
            "damping_ratio": 0.05,
            "ground_acceleration": [0.0, 2.0, -1.5, 1.2, -0.8, 0.4, 0.0],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["fundamental_period_s"] > 0.05
    assert len(data["frames"]) == 7
    assert len(data["top_ux_m"]) == 7
    assert max(abs(x) for x in data["base_shear_kN"]) > 0.1
    assert "1" in data["line_utilization"] or 1 in data["line_utilization"]
