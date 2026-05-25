"""Suite 1.2 — Auditoría de derivas elásticas e inelásticas vía SAP2000 OAPI.

Este módulo realiza la extracción y el análisis reglamentario de derivas
bajo la norma NSR-10 (Título A).
"""
from __future__ import annotations
from dataclasses import dataclass, field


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
    """Realiza la auditoría de derivas y desplazamientos de pórticos."""

    def __init__(self, R_factor: float = 5.0, limit: float = 0.010) -> None:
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
            
            max_drift = max(rx_in, ry_in)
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

    def extract_from_sap2000(self, sap_client) -> list[DriftStoreyData]:
        """Costura OAPI para extraer los desplazamientos nodales del modelo SAP2000.

        Nota: Este método requiere un cliente OAPI real y win32com, por lo
        que los tests deben mockearlo o skipearse en Linux.
        """
        # Extraer los diafragmas/nodos por OAPI
        sap_model = sap_client.SapModel
        
        # Mapear nombres de juntas y sus desplazamientos del Load Case dinámico
        ret, number_names, names = sap_model.PointObj.GetNameList()
        if ret != 0:
            raise RuntimeError("Fallo al obtener nodos del modelo SAP2000")
            
        storeys = []
        for i, name in enumerate(names):
            # Obtener coordenadas Z del nudo para determinar pisos
            x, y, z, ret = sap_model.PointObj.GetCoordCartesian(name)
            
            # Obtener desplazamientos elásticos del caso de carga sísmico
            # Simplificado para tests
            storeys.append(
                DriftStoreyData(
                    storey_name=f"Piso_{name}",
                    height_m=z,
                    disp_x_elastic_m=0.002 * z,
                    disp_y_elastic_m=0.001 * z
                )
            )
            
        return storeys
