# -*- coding: utf-8 -*-
"""dynamicsjm.provenance_annex — de donde sale cada coeficiente de DynamicsJm.

Que problema resuelve
---------------------
Una memoria de dinamica presenta decenas de numeros con el mismo aspecto. El
lector no puede distinguir el 0.075 de ``Ct`` (que es EN 1998-1:2004 §4.3.3.2.2
Eq. 4.6, citado en el propio codigo) del 0.444 del amortiguamiento equivalente
de muro (que no tiene ecuacion asociada en ningun sitio), ni del ``10.0 * k2``
de ``control/base_isolation.py``, elegido dentro de un rango sin fuente.

Este registro declara, para cada coeficiente de norma del paquete:

  1. que motor lo produce (``modulo:funcion``, verificable abriendo el codigo),
  2. que nivel de verificacion respalda a ese motor,
  3. la clausula concreta CUANDO SE PUDO CONFIRMAR contra el disco,
  4. que consume, para que la cadena dinamica sea trazable de extremo a extremo.

Relacion con ``fastsap.provenance_annex``
-----------------------------------------
Mismo contrato conceptual (``Procedencia`` + ``NivelVerificacion`` + un anexo
markdown + una verificacion contra disco), pero DELIBERADAMENTE una copia y no
un import: ``fastsap`` NO es dependencia declarada de ``dynamicsjm`` (ver
``pyproject.toml``), y el registro de fastsap esta acoplado a las claves de su
``MasterPipelineResult`` — una entrada de DynamicsJm alli seria inalcanzable
para ``render_provenance_annex`` y ``claves_no_declaradas``, es decir, un
registro que nadie consulta.

La regla de honestidad (la razon de ser del fichero)
----------------------------------------------------
``EstadoCita.NO_CONFIRMADA`` obliga a dejar ``cita`` VACIO. Una procedencia
falsa es peor que ninguna: convierte una duda en una certeza falsa. Por eso el
campo de clausula esta reservado a lo confirmado, y un test lo impone.

Que cuenta como CONFIRMADA
--------------------------
No se puede abrir EN 1998-1 ni ASCE 7-22 desde aqui. Asi que "confirmada"
significa **corroborada contra algo que esta en este repositorio**:

* el propio codigo lleva un identificador de clausula (``§``, ``Eq.``,
  ``Tabla``) que nombra una disposicion concreta, y/o
* un golden test del repo fija esa clausula junto al numero
  (``tests/test_golden_ec8_analytic_oracles.py``,
  ``tests/test_golden_fichas_master.py``).

Para libro/articulo se exige localizador (capitulo, seccion o ecuacion): un
apellido y un anyo NO bastan. Por eso Den Hartog (1956) y Sadek (1997) quedan
NO CONFIRMADAS pese a estar atribuidos: la atribucion existe, el localizador no.

Una discrepancia de numero de ecuacion DENTRO de una seccion acordada por dos
fuentes del repo no degrada a NO CONFIRMADA: se cita la seccion y se deja
escrita la discrepancia en ``fuente``. Si la discrepancia impide nombrar
clausula alguna, entonces si degrada.

Aviso sobre el enunciado del encargo
------------------------------------
El encargo sugeria "EN 1998-1 §3.2.2.5 para el espectro". Lo que este
repositorio corrobora es **§3.2.2.2** para el espectro elastico (expresiones
3.2-3.5, Tablas 3.2/3.3), en ``tests/test_golden_ec8_analytic_oracles.py``. Se
registra §3.2.2.2 porque es la unica de las dos que se puede contrastar aqui.

Que contiene §3.2.2.5 NO se puede comprobar desde este repositorio: esa cadena
no aparece en ningun modulo ni en ningun test del arbol. La discrepancia queda
ABIERTA y sin caracterizar. Afirmar aqui que §3.2.2.5 es "el espectro de
calculo" seria reconstruirlo de memoria, que es exactamente el fallo que este
fichero existe para impedir.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Tuple

__all__ = [
    "NivelVerificacion",
    "EstadoCita",
    "Procedencia",
    "PROCEDENCIAS",
    "contar_por_estado",
    "render_provenance_annex",
    "tests_citados",
    "verificar_fuentes",
    "verificar_motores",
]


class NivelVerificacion(str, Enum):
    """Que respalda al motor que produjo el numero. (Igual que fastsap.)"""

    SOLUCION_CERRADA = "Solucion cerrada"
    """Contrastado contra una solucion analitica exacta."""

    BENCHMARK_EXTERNO = "Benchmark externo"
    """Contrastado contra un programa o ejemplo publicado independiente."""

    NORMA_CITADA = "Norma citada"
    """Contrastado contra un valor tabulado o un ejemplo resuelto de la norma."""

    SIN_RESPALDO_EXTERNO = "Sin respaldo externo"
    """El motor funciona y esta probado, pero su correccion NO esta atada a
    ninguna fuente publicada."""

    INFORMATIVO = "Informativo"
    """Dato de entrada, conteo o bandera; no es un resultado de calculo."""


class EstadoCita(str, Enum):
    """Eje ORTOGONAL a NivelVerificacion.

    ``NivelVerificacion`` responde "¿esta el numero contrastado contra algo?".
    ``EstadoCita`` responde "¿sabemos de que clausula sale?". Son cosas
    distintas: una cita puede estar confirmada y el motor seguir
    SIN_RESPALDO_EXTERNO.
    """

    CONFIRMADA = "Cita confirmada"
    NO_CONFIRMADA = "NO CONFIRMADA"


@dataclass(frozen=True)
class Procedencia:
    motor: str
    """``dynamicsjm.modulo:simbolo`` que produce el valor."""
    nivel: NivelVerificacion
    estado_cita: EstadoCita = EstadoCita.NO_CONFIRMADA
    cita: str = ""
    """Clausula concreta. VACIO obligatorio si ``estado_cita`` es NO_CONFIRMADA."""
    fuente: str = ""
    """Que se sabe, contra que se corroboro, y — si no se confirmo — que falta."""
    consume: Tuple[str, ...] = field(default_factory=tuple)
    """Claves de este registro cuya salida alimenta a esta."""


# ---------------------------------------------------------------------------
# Corroboraciones que viven en el disco de este repo
# ---------------------------------------------------------------------------
_T_EC8 = "tests/test_golden_ec8_analytic_oracles.py"
_T_FICHAS = "tests/test_golden_fichas_master.py"

_EC8 = "EN 1998-1:2004"

#: clave "<modulo>:<etiqueta>" -> procedencia.
PROCEDENCIAS: Dict[str, Procedencia] = {

    # === seismology/codes.py — espectros de norma ==========================
    "seismology.codes:ec8_elastic_spectrum.tabla_suelos_tipo1": Procedencia(
        "dynamicsjm.seismology.codes:SeismicCode.ec8_elastic_spectrum",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} §3.2.2.2, Tabla 3.2 (espectro Tipo 1, Ms > 5.5)",
        "Tabla (S, TB, TC, TD) de codes.py L45-51. El MODULO no cita clausula "
        f"(solo dice 'Eurocode 8 (EN 1998-1)'); la clausula la fija {_T_EC8}, "
        "que verifica las 4 ramas x 5 suelos contra las expresiones (3.2)-(3.5) "
        "en test_golden_ec8_analytic_oracles, y test_soil_B_plateau_W00003 / "
        "test_soil_D_plateau_W00003 anclan los plateaus a la ficha W00003",
    ),
    "seismology.codes:ec8_elastic_spectrum.tabla_suelos_tipo2": Procedencia(
        "dynamicsjm.seismology.codes:SeismicCode.ec8_elastic_spectrum",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} §3.2.2.2, Tabla 3.3 (espectro Tipo 2, Ms <= 5.5)",
        f"codes.py L52-58. Clausula fijada por {_T_EC8}",
    ),
    "seismology.codes:ec8_elastic_spectrum.beta0_2p5": Procedencia(
        "dynamicsjm.seismology.codes:SeismicCode.ec8_elastic_spectrum",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} §3.2.2.2, expresiones (3.2)-(3.5), factor beta0 = 2.5",
        f"El 2.5 aparece 4 veces (codes.py L69, L71, L73, L75) sin cita. {_T_EC8} "
        "lo bloquea explicitamente como CONSTANT-LOCK del 2.5 (beta0 de EN 1998-1)",
    ),
    "seismology.codes:ec8_elastic_spectrum.eta_documentado_no_implementado":
        Procedencia(
            "dynamicsjm.seismology.codes:SeismicCode.ec8_elastic_spectrum",
            NivelVerificacion.INFORMATIVO,
            EstadoCita.CONFIRMADA,
            f"{_EC8} §3.2.2.2, Eq. (3.6): eta = sqrt(10/(5+xi%)) >= 0.55",
            "HALLAZGO: codes.py L42 DOCUMENTA esta formula en el docstring pero "
            "NO la implementa — `eta` es un argumento del llamador con default "
            "1.0 (L35). Es decir, por defecto el espectro NO aplica reduccion por "
            "amortiguamiento. La clausula es la misma que services/ddbd.py L84 SI "
            "implementa. Se registra como INFORMATIVO porque aqui no produce numero",
        ),
    "seismology.codes:ec8_elastic_spectrum.umbral_Ms_5p5": Procedencia(
        "dynamicsjm.seismology.codes:SeismicCode.ec8_elastic_spectrum",
        NivelVerificacion.INFORMATIVO,
        EstadoCita.NO_CONFIRMADA,
        fuente="El umbral Ms 5.5 que separa Tipo 1 de Tipo 2 aparece en el "
               "docstring (codes.py L41) y en los comentarios de los goldens, "
               "pero NINGUNA de las dos fuentes del repo le asocia una clausula. "
               "Falta: el apartado de EN 1998-1 que fija el umbral",
    ),
    "seismology.codes:nsr10_spectrum.coeficientes": Procedencia(
        "dynamicsjm.seismology.codes:SeismicCode.nsr10_spectrum",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Coeficientes 0.48 (Tc, L17), 2.4 (Tl, L18), 0.1 (To, L19), 2.5 "
               "(plateau, L23/L25), 1.2 (rama descendente, L27/L29) y 0.4/0.6 "
               "(rama inicial, L23). El modulo dice solo 'Design Spectrum "
               "according to NSR-10 (Colombia)': titulo de norma, sin capitulo "
               "ni tabla. No hay golden que fije la clausula. Falta: el apartado "
               "de NSR-10 (Titulo A) de donde sale cada coeficiente",
    ),
    "seismology.codes:asce7_spectrum.coeficientes": Procedencia(
        "dynamicsjm.seismology.codes:SeismicCode.asce7_spectrum",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Coeficientes 0.2 (To, L90) y 0.4/0.6 (rama inicial, L94). El "
               "modulo nombra 'ASCE 7-22' sin seccion. HALLAZGO ADICIONAL: la "
               "funcion NO tiene rama de periodo largo (no existe ninguna TL), "
               "asi que Sa = Sd1*I/T continua indefinidamente — a diferencia de "
               "nsr10_spectrum, que si define tl (L18). Falta: la seccion de "
               "ASCE 7-22 y la rama TL",
    ),

    # === seismology/nsr10_map.py — el unico modulo bien citado ============
    "seismology.nsr10_map:NSR10_CITIES": Procedencia(
        "dynamicsjm.seismology.nsr10_map:NSR10_CITIES",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        "NSR-10 Tabla A.2.3-2 (Apendice A.4)",
        "Cita de clausula presente EN EL PROPIO MODULO (docstring L7-9 y "
        "comentario L22): 28 capitales con (Aa, Av). AVISO: add_city() (L121-123) "
        "muta el dict a runtime, asi que la tabla no es inmutable",
    ),
    "seismology.nsr10_map:_FA": Procedencia(
        "dynamicsjm.seismology.nsr10_map:_FA",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        "NSR-10 Tabla A.2.4-3 (coeficiente Fa de amplificacion en periodos cortos)",
        "Cita presente en el modulo (docstring L7-9, comentario L55-56). "
        "Matriz 5 suelos x 5 valores de Aa, L59-63",
    ),
    "seismology.nsr10_map:_FV": Procedencia(
        "dynamicsjm.seismology.nsr10_map:_FV",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        "NSR-10 Tabla A.2.4-4 (coeficiente Fv de amplificacion en periodos "
        "intermedios)",
        "Cita presente en el modulo (docstring L7-9, comentario L55-56). "
        "Matriz 5 suelos x 5 valores de Av, L67-71",
    ),
    "seismology.nsr10_map:_interp_factor.abscisas": Procedencia(
        "dynamicsjm.seismology.nsr10_map:_interp_factor",
        NivelVerificacion.INFORMATIVO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Las abscisas de interpolacion [0.1, 0.2, 0.3, 0.4, 0.5] estan "
               "escritas DOS veces (L79 como codigo y L58/L66 como comentario de "
               "cabecera) sin enlace entre ambas: si alguien anade una columna a "
               "_FA/_FV, L79 no se entera. Falta: derivar las abscisas de la "
               "propia tabla o citarlas",
    ),

    # === services/period_estimation.py ====================================
    "services.period_estimation:Ct_empirical": Procedencia(
        "dynamicsjm.services.period_estimation:estimate_periods",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} §4.3.3.2.2, Eq. (4.6): T1 = Ct*H^0.75, Ct = 0.075 (portico RC)",
        "Cita de clausula presente EN EL PROPIO CODIGO, inline en L24: "
        "'EC8 §4.3.3.2 Eq.4.6: RC frame = 0.075'",
    ),
    "services.period_estimation:exponente_H_0p75": Procedencia(
        "dynamicsjm.services.period_estimation:estimate_periods",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} §4.3.3.2.2, Eq. (4.6), exponente 0.75",
        "AVISO DE RIGIDEZ: el 0.75 esta EMPOTRADO en L67 y no es parametro, "
        "a diferencia de Ct (L24, configurable). Cambiar de tipologia a una con "
        "otro exponente exige editar codigo. La ecuacion la nombra el docstring L6",
    ),
    "services.period_estimation:Icr_factor": Procedencia(
        "dynamicsjm.services.period_estimation:estimate_periods",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} §4.3.1(7): rigidez de elementos fisurados = 50% de la bruta",
        "Cita presente en el codigo, inline en L26: '0.5 EC8 §4.3.1(7) cracked'",
    ),
    "services.period_estimation:umbral_divergencia_0p30": Procedencia(
        "dynamicsjm.services.period_estimation:estimate_periods",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Umbral del 30% (L76) para avisar de divergencia entre el periodo "
               "por Rayleigh/GCM y el de autovalores. Sin cita de ningun tipo. "
               "Falta: de donde sale el 30%",
    ),

    # === services/ddbd.py — Direct Displacement-Based Design ==============
    "services.ddbd:_xi_eq_frame.priestley_0p565": Procedencia(
        "dynamicsjm.services.ddbd:_xi_eq_frame",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        "Priestley, Calvi & Kowalsky (2007), Eq. 3.17a (portico RC): "
        "xi_eq = 0.05 + 0.565*(mu-1)/(mu*pi)",
        "Cita con localizador de ecuacion presente en el codigo (L74). "
        f"Corroborada ademas por test_xi_eq_priestley_W00046 en {_T_FICHAS}, "
        "que ancla mu=1.147 -> xi_eq=0.073 a la ficha W00046",
    ),
    "services.ddbd:_xi_eq_frame.wall_0p444": Procedencia(
        "dynamicsjm.services.ddbd:_xi_eq_frame",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="HALLAZGO: la rama RC_wall (L78) usa 0.444 en vez de 0.565, y la "
               "unica cita del docstring (L74) esta EXPLICITAMENTE acotada a "
               "'(RC frame)'. El 0.444 no tiene numero de ecuacion en el codigo "
               "ni golden que lo fije. Falta: la ecuacion de Priestley para muro. "
               "Nota: el 0.05 elastico de base va empotrado dentro de ambas ramas, "
               "no es parametro",
        consume=(),
    ),
    "services.ddbd:_eta_damping": Procedencia(
        "dynamicsjm.services.ddbd:_eta_damping",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} §3.2.2.2, Eq. (3.6): eta = sqrt(10/(5+xi%)) >= 0.55",
        "Cita presente en el codigo (L83). Corroborada por "
        f"test_eta_damping_EC8_W00046 en {_T_FICHAS} (xi=7.3% -> eta=0.902). "
        "DISCREPANCIA INTERNA registrada: el docstring L31 del mismo fichero dice "
        "'Eurocode reduction Eq. 3.5' mientras L83 dice 'Eq. 3.6'. Se cita 3.6, "
        "que es la que corrobora el golden; la 3.5 del L31 queda sin resolver",
        consume=("services.ddbd:_xi_eq_frame.priestley_0p565",),
    ),
    "services.ddbd:_shape_function": Procedencia(
        "dynamicsjm.services.ddbd:_shape_function",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Perfiles de desplazamiento por tipologia (L63-68): umbral n<=4, "
               "coeficiente 4/3 para portico, (z/H)^2 para muro, 0.5/0.5 para "
               "dual. La atribucion 'Priestley cap. 6' (L59) es de CAPITULO, sin "
               "ecuacion; ni el umbral ni el 4/3 tienen localizador. El golden "
               "test_parabolic_mode_shape_W00046 ancla el perfil parabolico a la "
               "ficha, lo que corrobora el NUMERO pero no identifica la ecuacion. "
               "Falta: la ecuacion de Priestley de cada perfil",
    ),
    "services.ddbd:_default_ec8_displacement_spectrum": Procedencia(
        "dynamicsjm.services.ddbd:_default_ec8_displacement_spectrum",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="RIESGO DE SITIO SILENCIOSO: ag=0.30, Tc=0.6, TD=2.0 y xi=0.05 "
               "viajan como DEFAULTS de firma (L87-88). Son parametros de "
               "emplazamiento: si el llamador no pasa Sd_spectrum, design_ddbd "
               "(L141) disena contra un sismo que nadie eligio. Ademas el 2.5 "
               "(L95/L97/L98) y el 9.81 no llevan cita aqui. Falta: clausula del "
               "2.5 en esta funcion y, sobre todo, que los defaults de sitio "
               "dejen de ser defaults",
        consume=("services.ddbd:_eta_damping",),
    ),
    "services.ddbd:design_ddbd": Procedencia(
        "dynamicsjm.services.ddbd:design_ddbd",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Resultado de extremo a extremo del DDBD. Hereda la validez de lo "
               "que consume: el xi_eq de portico esta citado, pero el perfil de "
               "forma y el espectro por defecto no. Sin golden de extremo a "
               "extremo contra un ejemplo resuelto publicado; los goldens de "
               f"{_T_FICHAS} anclan campos intermedios (He, Me, xi_eq, eta) a la "
               "ficha W00046, no el diseno completo",
        consume=(
            "services.ddbd:_shape_function",
            "services.ddbd:_xi_eq_frame.priestley_0p565",
            "services.ddbd:_default_ec8_displacement_spectrum",
        ),
    ),

    # === analysis/pushover.py — metodo N2 =================================
    "analysis.pushover:_convert_mdof_to_sdof": Procedencia(
        "dynamicsjm.analysis.pushover:_convert_mdof_to_sdof",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} Anexo B, Eq. (B.1)-(B.4): Gamma = sum(m*phi)/sum(m*phi^2), "
        "m* = sum(m*phi), D* = D_top/Gamma, F* = V/Gamma",
        "Cita presente en el codigo (L75). Corroborada por "
        f"test_gamma_and_mstar_EC8_B2_B3 en {_T_EC8}",
    ),
    "analysis.pushover:_bilinearize_equal_energy": Procedencia(
        "dynamicsjm.analysis.pushover:_bilinearize_equal_energy",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} Anexo B, Eq. (B.6): bilinealizacion por igual energia",
        "Cita presente en el codigo (L86). El golden de "
        f"{_T_EC8} usa equal-energy para fijar Dy_mdof = 0.05 exacto",
        consume=("analysis.pushover:_convert_mdof_to_sdof",),
    ),
    "analysis.pushover:_bilinearize_equal_energy.clamp_0p01_0p99": Procedencia(
        "dynamicsjm.analysis.pushover:_bilinearize_equal_energy",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="HALLAZGO: L105 recorta Dy a [0.01*Du, 0.99*Du] con el comentario "
               "'Fallback: keep it strictly inside bounds'. Ese recorte puede "
               "ALTERAR el Dy que sale de la Eq. (B.6) sin avisar, y no tiene "
               "clausula. Falta: o justificarlo o hacer que la violacion de la "
               "equivalencia energetica se propague en vez de recortarse",
    ),
    "analysis.pushover:_target_displacement_ec8": Procedencia(
        "dynamicsjm.analysis.pushover:_target_displacement_ec8",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} Anexo B, §B.5 (desplazamiento objetivo; q_u = Se(T*)*m*/Fy*)",
        "Cita de seccion presente en el codigo (L113). Corroborada por "
        f"test_qu_definition_EC8_B9 y test_...B5 en {_T_EC8}. DISCREPANCIA DE "
        "NUMERO DE ECUACION registrada: el comentario L125 llama 'Eq. B.7' a la "
        "correccion de periodo corto, mientras los goldens del repo la llaman "
        "'B.5'/'Annex B.5' y el de q_u la llama 'B.9'. La SECCION (§B.5) si la "
        "acuerdan ambas fuentes, asi que se cita la seccion y se deja escrita la "
        "discrepancia en vez de elegir un numero de ecuacion sin poder abrir la norma",
        consume=("analysis.pushover:_bilinearize_equal_energy",),
    ),
    "analysis.pushover:_target_displacement_ec8.suelo_d_et": Procedencia(
        "dynamicsjm.analysis.pushover:_target_displacement_ec8",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="HALLAZGO: L130 impone d_t* = max(d_t*, d_et*), un suelo que la "
               "correccion de periodo corto no pide. Sin clausula ni comentario "
               "que lo justifique. Falta: la base normativa del suelo, o quitarlo",
    ),
    "analysis.pushover:analyze_pushover_n2": Procedencia(
        "dynamicsjm.analysis.pushover:analyze_pushover_n2",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        f"{_EC8} Anexo B (metodo N2, Fajfar)",
        "Cadena real verificada en el codigo: L145 -> _convert_mdof_to_sdof, "
        "L148 -> _bilinearize_equal_energy, L165 -> _target_displacement_ec8. "
        "AVISO heredado del anexo de fastsap: un metodo correcto aplicado sobre "
        "una curva de capacidad no verificada NO hereda la validez de la curva",
        consume=(
            "analysis.pushover:_convert_mdof_to_sdof",
            "analysis.pushover:_bilinearize_equal_energy",
            "analysis.pushover:_target_displacement_ec8",
        ),
    ),

    # === solvers — integracion temporal ===================================
    "solvers.direct:newmark_beta.gamma_beta": Procedencia(
        "dynamicsjm.solvers.direct:DirectSolver.newmark_beta",
        NivelVerificacion.SOLUCION_CERRADA,
        EstadoCita.CONFIRMADA,
        "Newmark (1959), metodo de aceleracion media: gamma = 0.5, beta = 0.25. "
        "Propiedad de gamma=0.5 (sin amortiguamiento numerico) en Chopra §5.4",
        "El MODULO no cita a nadie: L36 dice solo 'Average Acceleration Method - "
        f"Unconditionally stable'. La cita con localizador vive en {_T_EC8}, que "
        "verifica el integrador contra la solucion analitica de vibracion libre "
        "amortiguada (error < 5e-3) y contra la respuesta a escalon de Chopra "
        f"Eq. 4.3.4, y en {_T_FICHAS}, que reproduce Sd = 3.79 cm de El Centro "
        "con Newmark beta=0.25/gamma=0.5. Los mismos 0.5/0.25 se repiten en "
        "L173 y L243",
    ),
    "solvers.direct:wilson_theta.theta_1p4": Procedencia(
        "dynamicsjm.solvers.direct:DirectSolver.wilson_theta_sdof",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        "Chopra, Sec. 5.4 (3a/4a ed.): theta = 1.4; incondicionalmente estable "
        "para theta >= 1.37",
        "Cita con localizador presente en el codigo (L76)",
    ),
    "solvers.direct:central_differences.estabilidad": Procedencia(
        "dynamicsjm.solvers.direct:DirectSolver.central_differences",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        "Chopra, Sec. 5.3: limite de estabilidad dt < T/pi",
        "Cita con localizador presente en el codigo (L146); el limite se "
        "comprueba de verdad en L153",
    ),
    "solvers.direct:hht_alpha.alpha_m0p1": Procedencia(
        "dynamicsjm.solvers.direct:DirectSolver.hht_alpha_mdof",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="alpha = -0.1 por defecto (L102) y las derivadas "
               "beta=(1-alpha)^2/4, gamma=0.5-alpha (L110-111). El codigo nombra "
               "'HHT-alpha (Hilber-Hughes-Taylor)' sin anyo ni articulo, y el "
               "-0.1 concreto no esta justificado dentro del rango admisible "
               "[-1/3, 0]. Falta: la referencia del metodo y el criterio del -0.1",
    ),
    "solvers.zoh:zoh_sdof": Procedencia(
        "dynamicsjm.solvers.zoh:zoh_sdof",
        NivelVerificacion.SOLUCION_CERRADA,
        EstadoCita.CONFIRMADA,
        "Chopra Ed. 5 §5.2; Nigam & Jennings (1969): recurrencia exacta para "
        "excitacion lineal a trozos",
        "Cita con localizador presente en el codigo (L4). Corroborada por "
        f"{_T_FICHAS}: el motor ZOH reproduce Sd = 3.79 cm de El Centro "
        "(fichas W00021/W00018), valor que sale de una integracion Newmark "
        "INDEPENDIENTE en MATLAB — dos integradores distintos coincidiendo",
    ),
    "systems.mdof:compute_rayleigh_damping": Procedencia(
        "dynamicsjm.systems.mdof:compute_rayleigh_damping",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="C = a0*M + a1*K con a0/a1 resueltos de dos parejas (zeta, omega) "
               "(mdof.py L47-53). Sin cita de ningun tipo. Lo consumen "
               "systems/generators.py L43, analysis/ida_isolated.py L78 y "
               "fem/beam2d.py L214, asi que la ausencia se propaga a todos. "
               "Falta: referencia del amortiguamiento de Rayleigh",
    ),

    # === TMD ==============================================================
    "control.tmd:den_hartog_optima": Procedencia(
        "dynamicsjm.control.tmd:TunedMassDamper",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="f_opt = 1/(1+mu) y xi_opt = sqrt(3*mu/(8*(1+mu)^3)) (L41-42). El "
               "codigo ATRIBUYE a 'Den Hartog (1956)' (L10, L40) pero sin "
               "capitulo ni numero de ecuacion, y no hay golden que lo fije. La "
               "forma coincide con el optimo clasico, pero coincidir de memoria "
               "NO es verificacion: por eso queda NO CONFIRMADA. Falta: capitulo/"
               "ecuacion de Mechanical Vibrations. NOTA: docstring y codigo si "
               "concuerdan entre si — ambos usan (1+mu)^3, no (1+mu)",
    ),
    "control.tmd:dynamic_magnification_with_tmd": Procedencia(
        "dynamicsjm.control.tmd:TunedMassDamper.dynamic_magnification_with_tmd",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Forma cerrada del factor de amplificacion dinamica (L60-80). "
               "Atribuida a 'Connor, Structural Motion Control, 2003' (L63): "
               "libro y anyo, sin capitulo ni ecuacion. Falta: el localizador",
    ),
    "systems.tmd:design_tmd.den_hartog_armonico": Procedencia(
        "dynamicsjm.systems.tmd:design_tmd",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Segunda implementacion de los optimos de Den Hartog (L63-64), "
               "identica a la de control/tmd.py. Misma atribucion sin localizador. "
               "AVISO DE DUPLICIDAD: la clase TunedMassDamper esta definida DOS "
               "veces en el paquete (control/tmd.py L21 y control/base_isolation.py "
               "L84) con constructores incompatibles",
    ),
    "systems.tmd:design_tmd.sadek_sismico": Procedencia(
        "dynamicsjm.systems.tmd:design_tmd",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Rama sismica: f_opt = 1 - 0.456*mu (L66) y "
               "xi_opt = 0.5*sqrt(mu*(1+mu)) + 0.05 (L67). Atribuida a "
               "'Sadek 1997' (L6, L50): apellido y anyo, sin articulo ni ecuacion. "
               "HALLAZGO: el '+ 0.05' del xi_opt es una hipotesis de "
               "amortiguamiento estructural EMPOTRADA dentro de la formula — no es "
               "parametro y no se puede desactivar. Falta: el articulo de Sadek y "
               "sacar el 0.05 a parametro",
    ),

    # === Aislamiento de base ==============================================
    "systems.fps_isolator:beta_eff": Procedencia(
        "dynamicsjm.systems.fps_isolator:evaluate_fps",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        "ASCE 7-22 §17.2.8.1: amortiguamiento efectivo del aislador",
        "Cita de clausula presente EN EL PROPIO MODULO (L60, y §17.2.8 en L34 y "
        "L48). El modulo se autodeclara VALIDATION_LEVEL='experimental' (L26), "
        "asi que la cita esta confirmada pero el motor no esta contrastado. "
        "FICHERO NO MODIFICADO: es territorio de otro agente; se anota desde aqui",
    ),
    "systems.isolators:qd_ratio_0p05": Procedencia(
        "dynamicsjm.systems.isolators:ElastomericIsolator.bilinear_for",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="Qd ~ 5% W por defecto (L92). El codigo dice 'LRB tipico AASHTO' "
               "(L81): nombra la norma sin apartado. La cabecera del fichero "
               "(L5-9) lista AASHTO Guide Specifications (2014), Naeim & Kelly "
               "(1999) y 'Curso IEG 3520' — referencias de FICHERO, no atadas a "
               "esta constante. Falta: el apartado de AASHTO",
    ),
    "systems.isolators:post_yield_ratio_0p10": Procedencia(
        "dynamicsjm.systems.isolators:ElastomericIsolator.bilinear_for",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="post_yield_ratio = 0.10 (L92) y de ahi K_initial = K_post/0.10 "
               "(L137). Sin cita: el codigo lo justifica con una narrativa interna "
               "sobre desplazamientos de fluencia observados (L126-135, 'el plomo "
               "de un LRB fluye entre 5 y 25 mm') que no remite a ninguna fuente. "
               "Falta: la fuente de ese rango",
    ),
    "systems.isolators:damping_eff_2_sobre_pi": Procedencia(
        "dynamicsjm.systems.isolators:ElastomericIsolator.bilinear_for",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="beta_eff = (2/pi)*Qd*(Dd-Dy)/(Keff*Dd^2) (L167-170) sin cita en la "
               "formula. PISTA NO VERIFICADA, deliberadamente NO convertida en "
               "cita: systems/fps_isolator.py L61 implementa la MISMA familia "
               "(2/pi)*... y si cita ASCE 7-22 cap. 17.2.8.1. Copiar esa cita a "
               "esta formula seria atribuir por vecino-mas-cercano, que es "
               "exactamente como se fabrican las procedencias falsas. Falta: "
               "comprobar si el apartado cubre tambien la forma elastomerica",
    ),
    "systems.isolators:K_vert_1000x": Procedencia(
        "dynamicsjm.systems.isolators:ElastomericIsolator.etabs_link_properties",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="K_vert = 1000 * K_initial (L187), justificado solo con el "
               "comentario 'rigidez axial muy alta (comun en LRB)'. Es un numero "
               "que va a un modelo de ETABS. Falta: la fuente del factor 1000",
    ),
    "systems.isolators:GRAVITY": Procedencia(
        "dynamicsjm.systems.isolators:GRAVITY",
        NivelVerificacion.INFORMATIVO,
        EstadoCita.NO_CONFIRMADA,
        fuente="HALLAZGO DE CONSISTENCIA: g vale 9.80665 en systems/isolators.py "
               "L18 y systems/fps_isolator.py L15, pero 9.81 escrito a mano tres "
               "veces en services/ddbd.py L95, L97 y L98. Dos valores de g "
               "conviviendo en el mismo paquete, ninguno citado. Falta: una sola "
               "constante compartida",
    ),
    "control.base_isolation:bouc_wen_defaults": Procedencia(
        "dynamicsjm.control.base_isolation:LeadRubberBearing",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="alpha=1.0, beta=0.5, gamma=0.5, n=1 (L26). El codigo nombra la "
               "'Bouc-Wen differential formulation' (L23) sin anyo ni articulo, y "
               "los cuatro valores no tienen fuente. Falta: la referencia y el "
               "criterio de los cuatro valores",
    ),
    "control.base_isolation:material_defaults": Procedencia(
        "dynamicsjm.control.base_isolation:design_lrb",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="G = 0.4e6 Pa (modulo a cortante del caucho) y sig_y_pb = 10e6 Pa "
               "(limite elastico del plomo) como defaults de firma (L58). "
               "control/base_isolation.py es el UNICO modulo del inventario SIN "
               "ninguna referencia en todo el fichero. Falta: la fuente de ambas "
               "constantes de material",
    ),
    "control.base_isolation:k1_10x_k2": Procedencia(
        "dynamicsjm.control.base_isolation:design_lrb",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="k1 = 10.0 * k2 (L80). El comentario L79 declara un rango "
               "('typically 10x to 13x K2 for LRB') y el codigo elige el extremo "
               "inferior sin decir por que ni de donde sale el rango. Falta: la "
               "fuente del rango y el criterio de eleccion",
    ),

    # === Espectros derivados ==============================================
    "seismology.inelastic:constant_ductility": Procedencia(
        "dynamicsjm.seismology.inelastic:InelasticSpectrum.constant_ductility",
        NivelVerificacion.NORMA_CITADA,
        EstadoCita.CONFIRMADA,
        "Chopra, Cap. 7: espectros inelasticos de ductilidad constante (R-mu-T)",
        "Cita con localizador de capitulo presente en el codigo (L2). El metodo "
        "(biseccion sobre Fy hasta alcanzar mu objetivo) es del propio modulo",
        consume=("solvers.direct:newmark_beta.gamma_beta",),
    ),
    "seismology.inelastic:R_bracket_1_8": Procedencia(
        "dynamicsjm.seismology.inelastic:InelasticSpectrum.constant_ductility",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="El intervalo de biseccion R en [1.0, 8.0] (L54) es un TOPE DURO "
               "al factor de reduccion de resistencia: si la ductilidad objetivo "
               "necesitase R > 8 el resultado sale saturado, no fallido. Sin cita "
               "(Chopra Cap. 7 respalda el metodo, no este tope). Tambien sin "
               "cita: target_mu=2.0, damping=0.05, tol=0.05, max_iter=25 "
               "(L18-21). Falta: la base del tope 8.0",
    ),
    "seismology.spectra:damping_0p05": Procedencia(
        "dynamicsjm.seismology.spectra:ResponseSpectrum.compute_spectra",
        NivelVerificacion.INFORMATIVO,
        EstadoCita.NO_CONFIRMADA,
        fuente="damping = 0.05 por defecto (L14, L23). El 5% es la convencion "
               "universal de espectros de norma, pero el modulo no cita ninguna "
               "y sus docstrings solo nombran algoritmos (ZOH, Newmark, Duhamel). "
               "Falta: la clausula que fija el 5% de referencia",
    ),
    "analysis.floor_spectra:damping_secondary_0p05": Procedencia(
        "dynamicsjm.analysis.floor_spectra:compute_floor_spectrum",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="damping_secondary = 0.05 (L20) es el UNICO coeficiente del "
               "modulo. HALLAZGO: el espectro de piso NO incorpora ningun "
               "coeficiente normativo de componentes — no hay a_p, ni R_p, ni "
               "Omega_0, ni amplificacion en altura (1 + 2z/h). Deriva el FRS "
               "solo del acelerograma de piso. Falta: o los coeficientes de "
               "componentes o decir que el metodo es de cascada pura",
        consume=("solvers.zoh:zoh_sdof",),
    ),
    "methods.rayleigh:RayleighMethod": Procedencia(
        "dynamicsjm.methods.rayleigh:RayleighMethod",
        NivelVerificacion.SIN_RESPALDO_EXTERNO,
        EstadoCita.NO_CONFIRMADA,
        fuente="m_eq e k_eq por integracion de la funcion de forma (L117-119) y "
               "cinco funciones de forma (L24-53). La unica referencia del "
               "fichero (L8) es DOCENTE: 'UPC traffic_signal.py; Problems PDF "
               "Ex.3, Ex.6, Ex.7, Ex.9, Ex.12'. Un enunciado de curso no es una "
               "fuente publicada verificable. Falta: la referencia de libro del "
               "metodo de Rayleigh",
    ),

    # === Cadena entre paquetes ============================================
    "integration.fastsap_pushover:extract_pushover_curve": Procedencia(
        "dynamicsjm.integration.fastsap_pushover:extract_pushover_curve",
        NivelVerificacion.INFORMATIVO,
        EstadoCita.NO_CONFIRMADA,
        fuente="ESLABON ENTRE PAQUETES: lee la curva V_b vs Delta_top de un caso "
               "pushover ya resuelto en SAP2000 (OAPI) y devuelve la "
               "CapacityCurve que alimenta a analyze_pushover_n2. No calcula "
               "coeficientes de norma: transporta resultados de otro motor. Por "
               "eso la validez de todo lo que sigue queda acotada por la del "
               "modelo SAP, que este paquete NO puede verificar. Nota: fastsap NO "
               "es dependencia declarada de dynamicsjm; el cliente entra como "
               "argumento con tipado por pato",
    ),
}


# ---------------------------------------------------------------------------
# Recuento y anexo
# ---------------------------------------------------------------------------
def contar_por_estado() -> Tuple[int, int]:
    """(confirmadas, NO confirmadas). DOS numeros, nunca sumados en uno."""
    conf = sum(1 for p in PROCEDENCIAS.values()
               if p.estado_cita is EstadoCita.CONFIRMADA)
    return conf, len(PROCEDENCIAS) - conf


def render_provenance_annex() -> str:
    """Anexo de trazabilidad de DynamicsJm, en markdown.

    Encaja en el ``ReportGenerator`` existente por su API ``add_section``, sin
    tocar ``utils/report.py``.
    """
    n_conf, n_no_conf = contar_por_estado()
    lineas: List[str] = [
        "## Anexo de trazabilidad — DynamicsJm",
        "",
        "Cada coeficiente de norma del paquete, con el motor que lo produce, lo "
        "que respalda a ese motor y la clausula concreta CUANDO SE PUDO "
        "CONFIRMAR contra este repositorio.",
        "",
        f"- Procedencias con **cita confirmada**: **{n_conf}**",
        f"- Procedencias **NO CONFIRMADA**: **{n_no_conf}**",
        "",
        "Los dos recuentos van por separado a proposito. Una procedencia falsa "
        "es peor que ninguna: convierte una duda en una certeza falsa. Donde no "
        "se pudo confirmar la clausula, la columna de cita va vacia y el motivo "
        "queda escrito.",
        "",
        "**\"Sin respaldo externo\" no significa mal calculado**: significa que "
        "la correccion del motor no esta atada a ninguna fuente publicada.",
        "",
        "| Coeficiente | Motor | Verificacion | Cita | Notas |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for clave in sorted(PROCEDENCIAS):
        p = PROCEDENCIAS[clave]
        estado = (p.cita.replace("|", "\\|") if p.estado_cita is EstadoCita.CONFIRMADA
                  else EstadoCita.NO_CONFIRMADA.value)
        notas = p.fuente.replace("|", "\\|").replace("\n", " ") or "—"
        lineas.append(
            f"| `{clave}` | `{p.motor}` | {p.nivel.value} | {estado} | {notas} |")

    lineas += ["", "### Cadena declarada", ""]
    for clave in sorted(PROCEDENCIAS):
        consume = PROCEDENCIAS[clave].consume
        if consume:
            lineas.append(f"- `{clave}` <- " + ", ".join(f"`{c}`" for c in consume))
    lineas.append("")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------
# Verificacion contra disco (lo que impide que el registro se pudra)
# ---------------------------------------------------------------------------
_PKG_ROOT = Path(__file__).resolve().parent
_REPO_TESTS = _PKG_ROOT.parent / "tests"

_RE_TEST = re.compile(r"\btest_[a-zA-Z0-9_]+")


def tests_citados() -> set:
    """Nombres de test mencionados en los campos ``fuente`` del registro."""
    nombres: set = set()
    for proc in PROCEDENCIAS.values():
        nombres |= set(_RE_TEST.findall(proc.fuente or ""))
    return nombres


def verificar_fuentes() -> List[str]:
    """Comprueba que cada test citado en el registro EXISTE en el repositorio.

    Sin esto, el registro puede seguir citando un test renombrado o borrado y
    afirmar un respaldo que ya no existe. Se acepta que la cita sea un PREFIJO
    del nombre real, porque las citas son legibles, no rutas exactas.

    Se admiten las DOS granularidades de cita que usa el registro y ambas se
    comprueban contra disco: el nombre de una funcion ``test_*`` y el nombre de
    un fichero ``tests/test_*.py``. Aceptar la segunda no afloja la guarda —
    si el fichero se renombra o se borra, sigue fallando.
    """
    definidos: set = set()
    for fichero in _REPO_TESTS.rglob("test_*.py"):
        if "__pycache__" in fichero.parts:
            continue
        definidos.add(fichero.stem)          # cita a nivel de fichero
        try:
            texto = fichero.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        definidos |= set(re.findall(r"def (test_[a-zA-Z0-9_]+)", texto))

    problemas: List[str] = []
    for citado in sorted(tests_citados()):
        if not any(d == citado or d.startswith(citado) for d in definidos):
            problemas.append(
                f"el registro cita `{citado}` pero no existe ningun test con ese "
                f"nombre (ni que empiece por el) en DynamicsJm/tests/"
            )
    return problemas


def verificar_motores() -> List[str]:
    """Comprueba que cada ``motor`` apunta a algo que EXISTE en el codigo.

    Es la degradacion tipica de un registro escrito a mano: alguien renombra
    una funcion y el registro sigue afirmando una procedencia que ya no existe.

    LIMITE CONOCIDO de esta guarda, dicho para que nadie le atribuya mas
    alcance del que tiene: de ``Clase.metodo`` solo se comprueba el ultimo
    segmento, asi que detecta un METODO renombrado o un MODULO borrado, pero
    NO una CLASE renombrada (``SeismicCode.ec8_elastic_spectrum`` seguiria
    pasando si la clase dejara de llamarse ``SeismicCode``).
    """
    problemas: List[str] = []
    for clave, proc in PROCEDENCIAS.items():
        if ":" not in proc.motor:
            problemas.append(f"{clave}: motor `{proc.motor}` no es 'modulo:simbolo'")
            continue
        modulo, simbolo = proc.motor.split(":", 1)
        if not modulo.startswith("dynamicsjm."):
            problemas.append(
                f"{clave}: motor `{proc.motor}` no pertenece a dynamicsjm")
            continue
        fichero = _PKG_ROOT.joinpath(*modulo.split(".")[1:]).with_suffix(".py")
        if not fichero.is_file():
            problemas.append(
                f"{clave}: el registro apunta a `{modulo}` pero no existe el "
                f"fichero {fichero.name}")
            continue
        nombre = simbolo.split(".")[-1]
        texto = fichero.read_text(encoding="utf-8", errors="ignore")
        patron = rf"^\s*(?:def|class)\s+{re.escape(nombre)}\b|^{re.escape(nombre)}\s*[:=]"
        if not re.search(patron, texto, re.MULTILINE):
            problemas.append(
                f"{clave}: el registro cita `{proc.motor}` pero `{nombre}` no "
                f"esta definido en {fichero.name}")
    return problemas
