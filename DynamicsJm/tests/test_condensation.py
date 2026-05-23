from __future__ import annotations
import numpy as np
import pytest
from dynamicsjm.analysis.condensation import (
    static_condensation, condense_mass_lumped,
)


def test_condensation_shape():
    K = np.array([
        [10., -5., 2., 0.],
        [-5., 8., -3., 1.],
        [2., -3., 6., -2.],
        [0., 1., -2., 4.],
    ])
    K_red = static_condensation(K, keep_dofs=[0, 1], condense_dofs=[2, 3])
    assert K_red.shape == (2, 2)


def test_condensation_symmetric():
    K = np.array([
        [10., -5., 2., 0.],
        [-5., 8., -3., 1.],
        [2., -3., 6., -2.],
        [0., 1., -2., 4.],
    ])
    K_red = static_condensation(K, keep_dofs=[0, 1], condense_dofs=[2, 3])
    assert np.allclose(K_red, K_red.T, atol=1e-10)


def test_condensation_identity_when_no_coupling():
    # If Kut = 0, condensation should leave Kuu unchanged.
    K = np.array([
        [10., -2., 0., 0.],
        [-2., 8., 0., 0.],
        [0., 0., 6., -1.],
        [0., 0., -1., 4.],
    ])
    K_red = static_condensation(K, keep_dofs=[0, 1], condense_dofs=[2, 3])
    assert np.allclose(K_red, K[:2, :2])


def test_condensation_invalid_dofs_raise():
    K = np.eye(4)
    with pytest.raises(ValueError):
        static_condensation(K, keep_dofs=[0, 1], condense_dofs=[2])


def test_condense_mass_lumped():
    M = np.diag([1000., 2000., 0., 0.])
    M_red = condense_mass_lumped(M, keep_dofs=[0, 1])
    assert M_red.shape == (2, 2)
    assert np.allclose(np.diag(M_red), [1000., 2000.])
