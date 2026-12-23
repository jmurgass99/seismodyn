# -*- coding: utf-8 -*-
"""Pushover interno, masas modales de pórticos, TMD bajo sismo y DDBD frente a soluciones cerradas."""
from __future__ import annotations

import numpy as np
import pytest

from seismodyn import DDBDInput, design_ddbd
from seismodyn.analysis.ida import IncrementalDynamicAnalysis
from seismodyn.analysis.mrsa import ModalResponseSpectrumAnalysis
from seismodyn.control.response import ControlledMDOFResponse
from seismodyn.control.tmd import TunedMassDamper
from seismodyn.fem.beam2d import FrameAssembler
from seismodyn.services.ddbd import _default_ec8_displacement_spectrum
from seismodyn.systems.generators import BuildingGenerator
from seismodyn.systems.mdof import MDOFSystem


# --- Pushover ---------------------------------------------------------------
def _two_storey():
    return BuildingGenerator.create_shear_building(2, [1e5, 1e5], [10e6, 10e6])


def test_pushover_mecanismo_en_planta_baja():
    # Patrón 1:2 → S = (1, 2/3). V_max = min(500, 1000/(2/3)) = 500 kN; K_techo = 6 MN/m.
    r = _two_storey().perform_nonlinear_pushover(np.array([1.0, 2.0]), np.array([500e3, 1000e3]))
    assert r["V_base"].max() == pytest.approx(500e3)
    assert r["V_base"][-1] == pytest.approx(500e3)
    assert r["u_roof"][-1] == pytest.approx(0.05 * 6.0)
    assert np.all(np.diff(r["u_roof"]) > 0) and np.all(np.diff(r["V_base"]) >= 0)
    i = int(np.argmin(np.abs(r["u_roof"] - 500 / 6000)))
    assert r["u_roof"][i] == pytest.approx(500 / 6000)
    assert r["V_base"][i] == pytest.approx(500e3)
    assert r["yield_states"].tolist() == [True, False] and r["mechanism"]
    # El piso 2 sigue elástico: 500·(2/3)/10 000 = 33,3 mm; el resto va al piso 1.
    assert r["story_drifts"] == pytest.approx([0.30 - 1 / 30, 1 / 30])


def test_pushover_mecanismo_en_piso_superior():
    r = _two_storey().perform_nonlinear_pushover(np.array([1.0, 2.0]), np.array([1000e3, 400e3]))
    assert r["V_base"][-1] == pytest.approx(600e3)
    assert r["yield_states"].tolist() == [False, True]
    assert r["story_drifts"] == pytest.approx([0.06, 0.24])


@pytest.mark.parametrize("steps", [1, 10, 1000])
def test_pushover_no_depende_del_numero_de_pasos(steps):
    r = _two_storey().perform_nonlinear_pushover([1.0, 2.0], [500e3, 1000e3], max_steps=steps)
    assert r["V_base"][-1] == pytest.approx(500e3)
    assert r["u_roof"][-1] == pytest.approx(0.30)


def test_pushover_elastico_y_alturas_dadas():
    r = _two_storey().perform_nonlinear_pushover(
        [1.0, 2.0], [500e3, 1000e3], target_drift=0.005, story_heights=[4.0, 3.0])
    assert not r["mechanism"] and not r["yield_states"].any()
    assert r["u_roof"][-1] == pytest.approx(0.035)
    assert r["V_base"][-1] == pytest.approx(6e6 * 0.035)
    assert r["story_drifts"].sum() == pytest.approx(0.035)


def test_pushover_rechaza_lo_que_no_es_edificio_cortante():
    K = np.array([[3.0, -1.0, 0.4], [-1.0, 2.0, -1.0], [0.4, -1.0, 1.0]]) * 1e7
    sys = MDOFSystem(mass_matrix=np.eye(3) * 1e5, stiffness_matrix=K)
    with pytest.raises(ValueError, match="edificios cortantes"):
        sys.perform_nonlinear_pushover(np.ones(3), np.ones(3) * 1e5)
    with pytest.raises(ValueError):
        _two_storey().perform_nonlinear_pushover([1.0, -1.0], [1e5, 1e5])


# --- Masas modales de pórticos FEM ------------------------------------------
E_, I_, H_, L_ = 200e9, 1e-4, 3.0, 6.0


def _portal(m=(50e3, 40e3), lock_rot=False, rho=0.0):
    asm = FrameAssembler()
    for i in range(3):
        asm.add_node(2 * i, (0.0, i * H_))
        asm.add_node(2 * i + 1, (L_, i * H_))
    for i in range(2):
        for s in (0, 1):
            asm.add_element(2 * i + s, 2 * i + 2 + s, E=E_, A=1.0, I=I_, rho=rho)
        asm.add_element(2 * i + 2, 2 * i + 3, E=E_, A=1.0, I=I_, rho=rho)
        for s in (0, 1):
            for d in ("u", "v"):
                asm.add_point_mass(2 * i + 2 + s, d, m[i] / 2)
            if lock_rot:
                asm.fix_node(2 * i + 2 + s, dofs=("rot",))
    asm.fix_node(0)
    asm.fix_node(1)
    return asm


def test_portico_con_giros_bloqueados_equivale_al_edificio_cortante():
    fem = _portal(lock_rot=True).to_mdof_system().compute_modal_properties()
    k = 24 * E_ * I_ / H_ ** 3
    ref = BuildingGenerator.create_shear_building(2, [50e3, 40e3], [k, k]).compute_modal_properties()
    assert fem["total_mass"] == pytest.approx(90e3)
    assert fem["omegas"][:2] == pytest.approx(ref["omegas"], rel=1e-2)
    assert fem["meff_percentage"][:2] == pytest.approx(ref["meff_percentage"], abs=0.1)


@pytest.mark.parametrize("lumped", [True, False])
def test_portico_las_masas_efectivas_suman_la_masa_horizontal(lumped):
    p = _portal(rho=7850.0).to_mdof_system(lumped=lumped).compute_modal_properties()
    assert p["meff"].sum() == pytest.approx(p["total_mass"], rel=1e-9)
    assert p["meff_percentage"][0] > 80
    if lumped:   # la mitad inferior de los dos pilares de planta baja va a los apoyos
        assert p["total_mass"] == pytest.approx(90e3 + 7850.0 * (3 * H_ + 2 * L_))


def test_los_modos_verticales_no_tienen_masa_sismica():
    sys = _portal().to_mdof_system()
    r = sys.seismic_influence()
    assert sorted(set(r)) == [0.0, 1.0] and r.sum() == 4
    p = sys.compute_modal_properties()
    vertical = np.linalg.norm(p["phi"][r == 0], axis=0) > 10 * np.linalg.norm(p["phi"][r == 1], axis=0)
    assert vertical.any() and p["meff_percentage"][vertical].max() < 0.1


def test_edificio_cortante_no_cambia():
    sys = _two_storey()
    p = sys.compute_modal_properties()
    assert np.all(sys.seismic_influence() == 1)
    assert p["total_mass"] == pytest.approx(2e5)
    assert p["meff_percentage"].sum() == pytest.approx(100)


def test_mrsa_e_ida_rechazan_porticos_con_gdl_verticales():
    sys = _portal().to_mdof_system(damping_ratio=0.05)
    with pytest.raises(ValueError, match="GDL lateral por piso"):
        ModalResponseSpectrumAnalysis(sys, lambda T: 1.0)
    with pytest.raises(ValueError, match="GDL lateral por piso"):
        IncrementalDynamicAnalysis(sys, np.sin(np.arange(50.0)), 0.02).run([0.1])


def test_influencia_se_conserva_al_anadir_un_tmd():
    sys = _portal().to_mdof_system()
    u_dof = int(np.flatnonzero(sys.seismic_influence())[-1])
    ctrl = ControlledMDOFResponse(sys).attach_tmd(u_dof, TunedMassDamper(90e3, 1e7, 0.02))
    assert ctrl.assemble().seismic_influence().tolist() == sys.seismic_influence().tolist() + [1.0]


def test_vector_de_influencia_de_tamano_erroneo():
    sys = MDOFSystem(mass_matrix=np.eye(2), stiffness_matrix=np.eye(2), influence_vector=np.ones(3))
    with pytest.raises(ValueError, match="influence_vector"):
        sys.compute_modal_properties()


# --- TMD bajo sismo ----------------------------------------------------------
def test_tmd_sobre_base_rigida_es_un_oscilador_simple():
    # Con el edificio rígido el TMD es un SDOF: m·ü + c·u̇ + k·u = −m·a_g.
    tmd = TunedMassDamper(1e6, 4e7, 0.02)
    ctrl = ControlledMDOFResponse(BuildingGenerator.create_shear_building(1, 1e6, 1e13)).attach_tmd(0, tmd)
    w, dt = 3.0, 0.005
    t, u, _, _ = ctrl.seismic_response(np.sin(w * np.arange(0, 60, dt)), dt)
    exact = tmd.m_t / abs(tmd.k_t - tmd.m_t * w ** 2 + 1j * w * tmd.c_t)
    assert np.max(np.abs(u[t > 40, 1])) == pytest.approx(exact, rel=5e-3)


def test_tmd_regimen_permanente_con_edificio_flexible():
    m, k, w, dt = 1e6, 4e7, 6.0, 0.002
    tmd = TunedMassDamper(m, k, 0.02)
    b = BuildingGenerator.create_shear_building(1, m, k, damping_ratio=0.02)
    t, u, _, _ = ControlledMDOFResponse(b).attach_tmd(0, tmd).seismic_response(
        np.sin(w * np.arange(0, 80, dt)), dt)
    c = 2 * 0.02 * np.sqrt(k * m)
    zt = tmd.k_t + 1j * w * tmd.c_t                       # rigidez dinámica del enlace
    Z = np.array([[k + 1j * w * c + zt - m * w ** 2, -zt], [-zt, zt - tmd.m_t * w ** 2]])
    U = np.linalg.solve(Z, -np.array([m, tmd.m_t]))
    tail = t > 60
    assert np.max(np.abs(u[tail, 0])) == pytest.approx(abs(U[0]), rel=5e-3)
    assert np.max(np.abs(u[tail, 1] - u[tail, 0])) == pytest.approx(abs(U[1] - U[0]), rel=5e-3)


# --- DDBD -------------------------------------------------------------------
def _ddbd(n=10, btype="frame", **kw):
    kw.setdefault("ag_g", 0.30)
    return design_ddbd(DDBDInput(
        n_stories=n, masses=(1e5,) * n, heights=tuple(3.0 * i for i in range(1, n + 1)),
        target_drift=kw.pop("target_drift", 0.01), building_type=btype, **kw))


@pytest.mark.parametrize("btype", ["frame", "wall", "dual"])
@pytest.mark.parametrize("n", [1, 2, 4, 5, 10, 15])
def test_la_deriva_maxima_es_la_objetivo(btype, n):
    d = np.array(_ddbd(n, btype).delta_profile)
    assert np.max(np.diff(d, prepend=0.0)) / 3.0 == pytest.approx(0.01)


def test_perfil_de_portico_escala_con_el_primer_piso():
    # Priestley: Δi = δi·Δc/δc, con c = 1. δ1 = (4/3)·0,1·(1 − 0,025) = 0,13; Δ1 = 30 mm.
    r = _ddbd(10)
    assert r.delta_profile[0] == pytest.approx(0.030)
    assert r.delta_profile[-1] == pytest.approx(0.030 / 0.13)


def test_muro_critico_en_cubierta_y_alturas_desiguales():
    # Muro de 10 pisos: última deriva de la forma = (1 − 0,81)/3; Δtop = 0,03/0,19.
    assert _ddbd(10, "wall").delta_profile[-1] == pytest.approx(0.03 / 0.19)
    r = design_ddbd(DDBDInput(5, (1e5,) * 5, (5.0, 8.0, 11.0, 14.0, 17.0), target_drift=0.01, ag_g=0.3))
    assert r.delta_profile[0] == pytest.approx(0.05)


def test_ag_cambia_el_diseno():
    # En T_C–T_D, S_d ∝ a_g·T: con Δd fijo, T_e ∝ 1/a_g y V_b ∝ a_g².
    a, b = _ddbd(4, ag_g=0.30), _ddbd(4, ag_g=0.45)
    assert 0.6 < b.Te < a.Te < 2.0
    assert a.Te / b.Te == pytest.approx(1.5, rel=1e-5)
    assert b.Vb / a.Vb == pytest.approx(1.5 ** 2, rel=1e-5)
    assert _ddbd(4, ag_g=0.30, soil_factor=1.5).Vb == pytest.approx(b.Vb)


def test_te_cumple_el_espectro():
    r = _ddbd(4)
    Sd = _default_ec8_displacement_spectrum(ag=0.30, xi=r.xi_eq)
    assert Sd(r.Te) == pytest.approx(r.delta_d, rel=1e-6)
    assert not r.warnings


def test_avisos_de_ag_y_de_espectro_insuficiente():
    assert any("a_g no indicada" in w for w in _ddbd(4, ag_g=None).warnings)
    r = _ddbd(4, ag_g=0.05)
    assert any("no llega" in w for w in r.warnings)
    assert r.Te == pytest.approx(2.0, abs=2e-3)


def test_espectro_del_usuario_con_maximo_intermedio_no_avisa():
    # S_d decrece tras 2 s pero sí alcanza Δd antes; el aviso antiguo miraba solo T = 4 s.
    r = _ddbd(4, Sd_spectrum=lambda T: 0.2 * np.sin(np.pi * T / 4), ag_g=None)
    assert not r.warnings
    assert 0.2 * np.sin(np.pi * r.Te / 4) == pytest.approx(r.delta_d, rel=1e-5) and r.Te < 2


@pytest.mark.parametrize("kw", [{"btype": "muro"}, {"ag_g": 0.0}, {"Tc": 3.0}, {"soil_factor": -1.0}])
def test_ddbd_rechaza_entradas_invalidas(kw):
    with pytest.raises(ValueError):
        _ddbd(4, **kw)
    with pytest.raises(ValueError, match="acumuladas"):
        design_ddbd(DDBDInput(2, (1e5, 1e5), (3.0, 3.0)))


def test_api_ddbd_usa_la_ag_de_la_peticion():
    pytest.importorskip("fastapi")
    from seismodyn.api.app import api_ddbd
    body = {"n_stories": 4, "masses": [1e5] * 4, "heights": [3, 6, 9, 12], "target_drift": 0.01}
    lo, hi = api_ddbd({**body, "ag_g": 0.30}), api_ddbd({**body, "ag_g": 0.45})
    assert hi["Vb_base_shear"] / lo["Vb_base_shear"] == pytest.approx(2.25, rel=1e-5)
    assert lo["warnings"] == []
    assert any("a_g" in w for w in api_ddbd(body)["warnings"])
