import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from .results import DynamicResults

class InterventoriaReviewEngine:
    def __init__(self, system, results: DynamicResults, code_params: Dict = None):
        self.system = system
        self.results = results
        self.code_params = code_params or {}
        self.findings = [] # List of dicts: {item, observation, code, severity}

    def declare_assumptions(self):
        """
        Extracts and lists the core assumptions of the model.
        """
        assumptions = []
        n_dof = self.system.mass_matrix.shape[0]
        assumptions.append(f"• Tipo estructural: Edificio MDOF ({n_dof} niveles)")
        
        if self.system.damping_matrix is not None:
            assumptions.append("• Amortiguamiento: Rayleigh (Proporcional)")
        else:
            assumptions.append("• Amortiguamiento: No declarado / Nulo")
            
        assumptions.append(f"• Norma de referencia: {self.code_params.get('code_name', 'No especificada')}")
        assumptions.append(f"• Grupo de Uso: {self.code_params.get('uso', 'I')}")
        
        return assumptions

    def verify_normative(self):
        """
        Translates raw checks into interventoría language.
        """
        summary = self.results.get_max_summary()
        modal = self.system.compute_modal_properties()
        t1 = modal["periods"][0]
        
        # 1. Drift Check
        limit = 0.01 # 1% standard
        if summary["max_drift"] <= limit:
            self.findings.append({
                "item": "Deriva",
                "observation": f"Cumple ({summary['max_drift']*100:.2f}% < {limit*100}%)",
                "code": "NSR-10 Cap. A",
                "severity": "Baja"
            })
        else:
            self.findings.append({
                "item": "Deriva",
                "observation": f"EXCEDE LÍMITE ({summary['max_drift']*100:.2f}% > {limit*100}%)",
                "code": "NSR-10 Cap. A",
                "severity": "ALTA"
            })

        # 2. Period Check
        if t1 > 2.0:
            self.findings.append({
                "item": "Periodo T1",
                "observation": f"Flexibilidad alta ({t1:.2f}s). Requiere justificación especial.",
                "code": "NSR-10 Cap. A",
                "severity": "Media"
            })

    def check_numerical_validity(self):
        dt = self.results.t[1] - self.results.t[0]
        modal = self.system.compute_modal_properties()
        t_min = np.min(modal["periods"])
        
        if dt > t_min / 10:
            self.findings.append({
                "item": "Paso de tiempo",
                "observation": f"Δt={dt:.3f}s es alto respecto a T_min/10 ({t_min/10:.3f}s).",
                "code": "Numérico",
                "severity": "Media"
            })

    def identify_structural_risks(self):
        summary = self.results.get_max_summary()
        crit_story = summary["critical_story_drift"]
        
        if crit_story >= self.system.mass_matrix.shape[0] - 1:
            self.findings.append({
                "item": "Riesgo Sísmico",
                "observation": "Concentración de deriva en niveles superiores (latigazo).",
                "code": "Dinámica",
                "severity": "Media"
            })

    def generate_findings_matrix(self) -> pd.DataFrame:
        return pd.DataFrame(self.findings)

    def generate_interventoria_concept(self) -> str:
        assumptions = self.declare_assumptions()
        
        # Final Judgment
        high_severity = any(f["severity"] == "ALTA" for f in self.findings)
        med_severity = any(f["severity"] == "Media" for f in self.findings)
        
        if high_severity:
            concept = "NO FAVORABLE"
        elif med_severity:
            concept = "FAVORABLE CON OBSERVACIONES"
        else:
            concept = "FAVORABLE"
            
        report = f"""
==================================================
   CONCEPTO TÉCNICO DE INTERVENTORÍA
==================================================

1. SUPUESTOS DECLARADOS:
"""
        for a in assumptions:
            report += f"   {a}\n"
            
        report += "\n2. MATRIZ DE HALLAZGOS:\n"
        df = self.generate_findings_matrix()
        report += df.to_string(index=False)
        
        report += f"""

3. CONCEPTO TÉCNICO FINAL:
   >>> {concept} <<<

   Nota: Este concepto se basa en la auditoría de los resultados
   proporcionados y no exime de responsabilidad al diseñador.

==================================================
"""
        return report
