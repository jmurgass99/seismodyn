"""Auditoría de derivas elásticas e inelásticas, con lectura opcional vía SAP2000 OAPI.

Este módulo realiza la extracción y el análisis reglamentario de derivas
bajo la norma NSR-10 (Título A).
"""
from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot

_N_M_C = 10            # eUnits de la OAPI: N, m, C
_OBJECT_ELM = 0        # eItemTypeElm.ObjectElm
_TOL_PLOMO_M = 0.01    # desvío en planta admitido entre nudos de un mismo eje
_CASE_FINISHED = 4     # Analyze.GetCaseStatus: 1 sin ejecutar, 2 no arrancó, 3 sin terminar
_DISPL_NULO_M = 1e-9   # por debajo, el caso no mueve la estructura


@dataclass(frozen=True)
class DriftStoreyData:
    storey_name: str
    height_m: float
    disp_x_elastic_m: float
    disp_y_elastic_m: float


@dataclass(frozen=True)
class StoryDriftResult:
    storey_name: str
    height_m: float
    elastic_drift_x: float
    elastic_drift_y: float
    inelastic_drift_x: float
    inelastic_drift_y: float
    max_drift_ratio: float
    limit: float
    ok: bool


class StoryDriftAuditor:
    """Audita derivas de piso según NSR-10 A.6.3.

    Args:
        R_factor: multiplica los desplazamientos antes de comparar con el límite. Solo
            procede si vienen de fuerzas ya divididas por R (E = Fs/R, A.3.7). Si vienen
            de las fuerzas sísmicas Fs sin reducir, use ``R_factor=1``.
        limit: deriva máxima como fracción de la altura de piso (Tabla A.6.4-1).
        torsional_irregularity: ``False`` para edificios sin irregularidad en planta 1aP
            ni 1bP o con diafragma flexible: rige la mayor de las dos direcciones, en el
            centro de masa (A.6.3.1.1). ``True`` si la tienen: rige la raíz de la suma de
            cuadrados de ambas (ecuación A.6.3-1), y hay que auditar cada eje vertical de
            columna y los bordes de muro, con desplazamientos totales.
    """

    def __init__(self, R_factor: float = 5.0, limit: float = 0.010,
                 torsional_irregularity: bool = False) -> None:
        self.torsional_irregularity = torsional_irregularity
        self.R_factor = R_factor
        self.limit = limit

    def audit_storey_drifts(
        self,
        storeys: list[DriftStoreyData]
    ) -> list[StoryDriftResult]:
        """Calcula y audita las derivas inelásticas entre pisos.

        Deriva = R * (disp[i] - disp[i-1]) / h
        """
        if not storeys:
            return []
            
        results = []
        # Ordenar por altura ascendente para calcular derivas relativas
        sorted_storeys = sorted(storeys, key=lambda s: s.height_m)
        
        for i, st in enumerate(sorted_storeys):
            if i == 0:
                # Primer nivel respecto a la base (apoyos fijos en 0.0)
                dh = st.height_m
                dx = st.disp_x_elastic_m
                dy = st.disp_y_elastic_m
            else:
                prev = sorted_storeys[i-1]
                dh = st.height_m - prev.height_m
                dx = st.disp_x_elastic_m - prev.disp_x_elastic_m
                dy = st.disp_y_elastic_m - prev.disp_y_elastic_m
                
            if dh <= 0:
                raise ValueError(f"Altura de entrepiso no válida para el nivel {st.storey_name}")
                
            rx_el = abs(dx) / dh
            ry_el = abs(dy) / dh
            
            rx_in = rx_el * self.R_factor
            ry_in = ry_el * self.R_factor
            
            max_drift = hypot(rx_in, ry_in) if self.torsional_irregularity else max(rx_in, ry_in)
            ok = max_drift <= self.limit
            
            results.append(
                StoryDriftResult(
                    storey_name=st.storey_name,
                    height_m=st.height_m,
                    elastic_drift_x=rx_el,
                    elastic_drift_y=ry_el,
                    inelastic_drift_x=rx_in,
                    inelastic_drift_y=ry_in,
                    max_drift_ratio=max_drift,
                    limit=self.limit,
                    ok=ok
                )
            )
            
        return results

    def extract_from_sap2000(
        self,
        sap_client,
        *,
        joints: Sequence[str],
        load_case_x: str,
        load_case_y: str,
        base_joint: str,
    ) -> list[DriftStoreyData]:
        """Lee de SAP2000 los desplazamientos de un eje vertical, un nudo por piso.

        Args:
            sap_client: cliente con ``.SapModel`` (convenio comtypes: los argumentos de
                salida primero y el código de retorno al final).
            joints: nudos de una misma vertical, uno por piso, sin el de la base.
            base_joint: nudo de la base de esa vertical. Alturas y desplazamientos se
                miden respecto a él, de modo que valen bases a cualquier cota y con
                resortes o aisladores.
            load_case_x, load_case_y: casos ya analizados; se lee U1 del primero y U2
                del segundo.
                No se comprueba que sean laterales ni que correspondan a su dirección: un
                caso de gravedad o X e Y intercambiados también dan un resultado.

        U1 y U2 son ejes locales del nudo, así que se rechazan los nudos girados: ahí no
        coinciden con X e Y globales. También se rechazan las combinaciones, los casos sin
        analizar o que no mueven la estructura en su dirección, los casos con varios pasos y las envolventes Max/Min
        (p. ej. espectro de respuesta): restar máximos modales combinados no da la deriva
        y la subestima.

        Raises:
            ValueError: nudos o casos no válidos, o resultados que no sirven para derivas.
            RuntimeError: SAP2000 devuelve un error o no tiene resultados.
        """
        base = str(base_joint)
        joints = [str(j) for j in joints]
        if not joints or len({base, *joints}) != len(joints) + 1:
            raise ValueError("joints debe tener al menos un nudo, ninguno repetido y sin el de la base")
        nodes = [base, *joints]
        model = sap_client.SapModel

        units = model.GetPresentUnits()
        self._check(model.SetPresentUnits(_N_M_C), "SetPresentUnits(N, m, C)")
        try:
            coords = {}
            for name in nodes:
                x, y, z, ret = model.PointObj.GetCoordCartesian(name, 0.0, 0.0, 0.0)
                self._check(ret, f"GetCoordCartesian({name})")
                coords[name] = (x, y, z)
                a, b, c, advanced, ret = model.PointObj.GetLocalAxes(name, 0.0, 0.0, 0.0, False)
                self._check(ret, f"GetLocalAxes({name})")
                if advanced or any(abs(g) > 1e-6 for g in (a, b, c)):
                    raise ValueError(
                        f"el nudo {name} tiene ejes locales girados: U1 y U2 no son X e Y globales"
                    )
            x0, y0, z0 = coords[base]
            fuera = [n for n, (x, y, _) in coords.items() if hypot(x - x0, y - y0) > _TOL_PLOMO_M]
            if fuera:
                raise ValueError(f"los nudos {fuera} no están en la vertical de {base} (A.6.1.2)")
            bajos = [n for n in joints if coords[n][2] <= z0]
            if bajos:
                raise ValueError(f"los nudos {bajos} no están por encima de la base {base}")

            self._check_cases(model, (load_case_x, load_case_y))
            ux = self._read_displacements(model, load_case_x, nodes, "U1")
            uy = self._read_displacements(model, load_case_y, nodes, "U2")
        finally:
            model.SetPresentUnits(units)

        storeys = [
            DriftStoreyData(
                storey_name=f"Piso_{name}",
                height_m=coords[name][2] - z0,
                disp_x_elastic_m=ux[name] - ux[base],
                disp_y_elastic_m=uy[name] - uy[base],
            )
            for name in joints
        ]
        return sorted(storeys, key=lambda s: s.height_m)

    @staticmethod
    def _check(ret, what: str) -> None:
        if ret != 0:
            raise RuntimeError(f"SAP2000: {what} devolvió {ret}")

    @classmethod
    def _check_cases(cls, model, cases: Sequence[str]) -> None:
        """Rechaza combinaciones, casos inexistentes y casos sin resultados."""
        _n, names, ret = model.LoadCases.GetNameList(0, [])
        cls._check(ret, "LoadCases.GetNameList")
        _n, combos, ret = model.RespCombo.GetNameList(0, [])
        cls._check(ret, "RespCombo.GetNameList")
        _n, run_names, status, ret = model.Analyze.GetCaseStatus(0, [], [])
        cls._check(ret, "GetCaseStatus")
        status_of = dict(zip(run_names or (), status or ()))
        for case in cases:
            if case not in (names or ()):
                if case in (combos or ()):
                    raise ValueError(f"{case} es una combinación: indique un caso de carga")
                raise ValueError(f"el caso {case} no existe en el modelo")
            if status_of.get(case) != _CASE_FINISHED:
                raise RuntimeError(f"el caso {case} no está analizado: ejecute el análisis antes")

    @classmethod
    def _read_displacements(cls, model, case: str, joints: list[str], component: str) -> dict[str, float]:
        """Desplazamiento de cada nudo en un caso de un solo resultado."""
        setup = model.Results.Setup
        cls._check(setup.DeselectAllCasesAndCombosForOutput(), "DeselectAllCasesAndCombosForOutput")
        cls._check(setup.SetCaseSelectedForOutput(case), f"SetCaseSelectedForOutput({case})")
        out = {}
        for name in joints:
            n, _obj, _elm, _case, step_type, _step, u1, u2, *_rest, ret = model.Results.JointDispl(
                name, _OBJECT_ELM, 0, [], [], [], [], [], [], [], [], [], [], []
            )
            cls._check(ret, f"JointDispl({name}, {case})")
            if n == 0:
                raise RuntimeError(f"SAP2000: el caso {case} no tiene resultados en el nudo {name}")
            if n > 1 or str(step_type[0]).strip().lower() in ("max", "min"):
                raise ValueError(
                    f"el caso {case} da {n} resultado(s) de tipo {step_type[0]!r} en el nudo {name}: "
                    "la deriva exige desplazamientos simultáneos, no envolventes ni varios pasos"
                )
            out[name] = float((u1 if component == "U1" else u2)[0])
        if max(abs(u) for u in out.values()) < _DISPL_NULO_M:
            raise ValueError(
                f"el caso {case} no produce desplazamiento {component}: revise que tenga fuerza "
                "horizontal en esa dirección"
            )
        return out
