"""Invariantes físicos del análisis modal MDOF (regression-lock del núcleo).

Estos invariantes son exactos para un edificio a cortante con matriz de masa
diagonal y deben cumplirse SIEMPRE; bloquean derivas en `MDOFSystem`
(normalización modal, ordenación de frecuencias, regla de suma de masas).
"""
import numpy as np
import pytest

from dynamicsjm.systems.mdof import MDOFSystem


def _shear_building(n: int = 3, m: float = 1000.0, k: float = 1.0e6) -> MDOFSystem:
    """Edificio a cortante de n pisos: M diagonal, K tridiagonal estándar."""
    M = np.diag([float(m)] * n)
    K = np.zeros((n, n))
    for i in range(n):
        K[i, i] += k                 # rigidez al piso inferior (o suelo en i=0)
        if i + 1 < n:
            K[i, i] += k             # rigidez al piso superior
            K[i, i + 1] -= k
            K[i + 1, i] -= k
    return MDOFSystem(mass_matrix=M, stiffness_matrix=K)


class TestMDOFModalInvariants:
    def test_omegas_no_negativas_y_ordenadas(self):
        omegas, _ = _shear_building().perform_modal_analysis()
        assert np.all(omegas >= 0.0)
        assert np.all(np.diff(omegas) >= -1e-9)  # ascendentes

    def test_modos_M_ortonormales(self):
        """φᵀ·M·φ = I (masa modal unitaria + ortogonalidad de modos)."""
        sys = _shear_building()
        _, phi = sys.perform_modal_analysis()
        gram = phi.T @ sys.mass_matrix @ phi
        assert np.allclose(gram, np.eye(phi.shape[1]), atol=1e-9)

    def test_periodos_consistentes_con_omegas(self):
        props = _shear_building().compute_modal_properties()
        assert np.allclose(props["periods"], 2.0 * np.pi / props["omegas"], rtol=1e-12)

    def test_suma_masas_efectivas_igual_masa_total(self):
        """Regla clásica de QA sísmico: Σ M_eff = M_total (vector influencia
        unitario, M diagonal) ⇒ participación de masa acumulada = 100%."""
        props = _shear_building(n=4, m=1500.0).compute_modal_properties()
        assert np.sum(props["meff"]) == pytest.approx(props["total_mass"], rel=1e-9)
        assert np.sum(props["meff_percentage"]) == pytest.approx(100.0, rel=1e-9)

    def test_masas_efectivas_no_negativas(self):
        props = _shear_building().compute_modal_properties()
        assert np.all(props["meff"] >= 0.0)
