# -*- coding: utf-8 -*-
"""Guarda del registro de PROCEDENCIAS de DynamicsJm.

Por que existe este fichero
---------------------------
``dynamicsjm/provenance_annex.py`` es una declaracion ESCRITA A MANO: no hay
forma de deducir de donde sale un coeficiente automaticamente. Lo unico que
impide que se pudra es que estos tests lo contrasten CONTRA EL DISCO:

* :func:`verificar_motores` — cada ``motor`` declarado apunta a un
  ``modulo:funcion`` que existe de verdad. Es la degradacion tipica: alguien
  renombra una funcion y el registro sigue afirmando una procedencia muerta.
* :func:`verificar_fuentes` — cada ``test_*`` citado en un campo ``fuente``
  existe. Copiado del contrato de ``fastsap.provenance_annex``.
* cadena — cada clave listada en ``consume`` existe en el registro.

Y la invariante de honestidad, que es la razon de ser del encargo:
una entrada NO CONFIRMADA no puede llevar clausula. El campo ``cita`` esta
reservado a lo confirmado; asi una duda no puede convertirse en certeza falsa
por descuido de edicion.
"""
from __future__ import annotations

import re

import pytest

from dynamicsjm import provenance_annex as pa


# ---------------------------------------------------------------------------
# 1. Forma del registro
# ---------------------------------------------------------------------------
def test_toda_procedencia_declara_motor_nivel_y_estado():
    assert pa.PROCEDENCIAS, "el registro esta vacio"
    for clave, proc in pa.PROCEDENCIAS.items():
        assert ":" in proc.motor, f"{clave}: motor debe ser 'modulo:funcion'"
        assert isinstance(proc.nivel, pa.NivelVerificacion), clave
        assert isinstance(proc.estado_cita, pa.EstadoCita), clave


# ---------------------------------------------------------------------------
# 2. LA invariante: una duda no puede disfrazarse de certeza
# ---------------------------------------------------------------------------
def test_no_confirmada_no_puede_llevar_clausula():
    """Si no se pudo confirmar la procedencia, el campo `cita` va VACIO.

    Una procedencia falsa es peor que ninguna: convierte una duda en una
    certeza falsa. Esta invariante lo hace estructuralmente imposible.
    """
    for clave, proc in pa.PROCEDENCIAS.items():
        if proc.estado_cita is pa.EstadoCita.NO_CONFIRMADA:
            assert proc.cita == "", (
                f"{clave} se declara NO CONFIRMADA pero lleva la clausula "
                f"'{proc.cita}'. El campo `cita` esta reservado a lo confirmado"
            )
            assert proc.fuente.strip(), (
                f"{clave} es NO CONFIRMADA y no dice que SI se sabe ni que falta"
            )


def test_confirmada_obliga_a_citar_clausula():
    for clave, proc in pa.PROCEDENCIAS.items():
        if proc.estado_cita is pa.EstadoCita.CONFIRMADA:
            assert proc.cita.strip(), (
                f"{clave} se declara CONFIRMADA sin decir contra que clausula"
            )


# ---------------------------------------------------------------------------
# 3. Contraste contra el disco (anti-podredumbre)
# ---------------------------------------------------------------------------
def test_todos_los_motores_existen_en_disco():
    problemas = pa.verificar_motores()
    assert problemas == [], "\n".join(problemas)


def test_todos_los_tests_citados_existen_en_disco():
    problemas = pa.verificar_fuentes()
    assert problemas == [], "\n".join(problemas)


def test_verificar_motores_detecta_un_motor_inventado(monkeypatch):
    """MUTACION: si el registro apunta a una funcion que no existe, se ve."""
    falsa = pa.Procedencia(
        "dynamicsjm.services.ddbd:funcion_que_no_existe_en_ningun_sitio",
        pa.NivelVerificacion.NORMA_CITADA,
        estado_cita=pa.EstadoCita.CONFIRMADA,
        cita="EN 1998-1:2004 §3.2.2.2",
    )
    monkeypatch.setattr(pa, "PROCEDENCIAS", {"clave": falsa})
    problemas = pa.verificar_motores()
    assert len(problemas) == 1
    assert "funcion_que_no_existe_en_ningun_sitio" in problemas[0]


def test_verificar_fuentes_detecta_un_test_inventado(monkeypatch):
    """MUTACION: si el registro cita un test borrado, se ve."""
    falsa = pa.Procedencia(
        "dynamicsjm.services.ddbd:design_ddbd",
        pa.NivelVerificacion.NORMA_CITADA,
        estado_cita=pa.EstadoCita.CONFIRMADA,
        cita="EN 1998-1:2004 §3.2.2.2",
        fuente="respaldado por test_este_test_no_existe_en_ningun_sitio",
    )
    monkeypatch.setattr(pa, "PROCEDENCIAS", {"clave": falsa})
    problemas = pa.verificar_fuentes()
    assert len(problemas) == 1
    assert "test_este_test_no_existe_en_ningun_sitio" in problemas[0]


# ---------------------------------------------------------------------------
# 4. Cadena: trazabilidad de extremo a extremo
# ---------------------------------------------------------------------------
def test_la_cadena_no_apunta_a_claves_inexistentes():
    for clave, proc in pa.PROCEDENCIAS.items():
        for consumida in proc.consume:
            assert consumida in pa.PROCEDENCIAS, (
                f"{clave} declara consumir `{consumida}`, que no esta en el "
                f"registro: la cadena esta rota"
            )


def test_la_cadena_no_tiene_ciclos():
    for clave in pa.PROCEDENCIAS:
        vistos: set = set()
        pila = [clave]
        while pila:
            actual = pila.pop()
            if actual in vistos:
                continue
            vistos.add(actual)
            pila.extend(pa.PROCEDENCIAS[actual].consume)
        assert clave not in {
            c for c in pa.PROCEDENCIAS[clave].consume
        }, f"{clave} se consume a si mismo"


def test_la_cadena_del_pushover_n2_esta_declarada():
    """El encargo pide trazabilidad de extremo a extremo de la cadena dinamica.

    ``analyze_pushover_n2`` (pushover.py:145/148/165) encadena de verdad
    conversion MDOF->SDOF -> bilinealizacion -> desplazamiento objetivo.
    """
    n2 = pa.PROCEDENCIAS["analysis.pushover:analyze_pushover_n2"]
    assert "analysis.pushover:_convert_mdof_to_sdof" in n2.consume
    assert "analysis.pushover:_bilinearize_equal_energy" in n2.consume
    assert "analysis.pushover:_target_displacement_ec8" in n2.consume


# ---------------------------------------------------------------------------
# 5. El anexo se rinde y distingue los dos recuentos
# ---------------------------------------------------------------------------
def test_el_anexo_separa_confirmadas_de_no_confirmadas():
    texto = pa.render_provenance_annex()
    assert "NO CONFIRMADA" in texto
    n_conf, n_no_conf = pa.contar_por_estado()
    assert n_conf > 0 and n_no_conf > 0
    # Los dos numeros van por separado, nunca sumados en un solo titular.
    assert str(n_conf) in texto and str(n_no_conf) in texto


def test_el_anexo_no_afirma_respaldo_donde_no_lo_hay():
    """Ninguna fila NO CONFIRMADA puede exhibir un simbolo de clausula."""
    texto = pa.render_provenance_annex()
    for linea in texto.splitlines():
        if "NO CONFIRMADA" in linea:
            assert "§" not in linea, (
                f"fila NO CONFIRMADA exhibiendo una clausula: {linea}"
            )


def test_el_anexo_encaja_en_el_ReportGenerator():
    """Consumidor real: `ReportGenerator` ya se exporta en __init__ y lo usan
    app/dashboard.py:577 y app/desktop.py:1076. El anexo entra por su API
    existente `add_section`, sin tocar report.py."""
    from dynamicsjm import ReportGenerator

    rep = ReportGenerator("prueba de trazabilidad")
    rep.add_section("Anexo de trazabilidad", pa.render_provenance_annex())
    md = rep.to_markdown()
    assert "Anexo de trazabilidad" in md
    assert "NO CONFIRMADA" in md


# ---------------------------------------------------------------------------
# 6. Cobertura: los modulos con coeficientes de norma estan inventariados
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("modulo", [
    "seismology.codes",
    "seismology.nsr10_map",
    "services.period_estimation",
    "services.ddbd",
    "analysis.pushover",
    "solvers.direct",
    "solvers.zoh",
    "control.tmd",
    "systems.tmd",
    "systems.isolators",
    "systems.fps_isolator",
    "control.base_isolation",
])
def test_cada_modulo_con_coeficientes_tiene_al_menos_una_procedencia(modulo):
    declarados = {c.split(":")[0] for c in pa.PROCEDENCIAS}
    assert modulo in declarados, (
        f"{modulo} calcula con coeficientes y no declara ninguna procedencia"
    )


def test_el_registro_no_inventa_ediciones_de_norma():
    """Toda cita a EN 1998-1 debe llevar la edicion que usa el repo (2004).

    El repo ya fija la edicion en tests/test_golden_ec8_analytic_oracles.py.
    Citar 'EN 1998-1' a secas deja la clausula sin anclar en el tiempo.
    """
    for clave, proc in pa.PROCEDENCIAS.items():
        if "EN 1998-1" in proc.cita:
            assert re.search(r"EN 1998-1:\d{4}", proc.cita), (
                f"{clave} cita EN 1998-1 sin edicion: '{proc.cita}'"
            )
