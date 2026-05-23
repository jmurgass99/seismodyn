from typing import Dict, List
from .results import DynamicResults

class StructuralDiagnosisEngine:
    def __init__(self, system, results: DynamicResults):
        self.system = system
        self.results = results

    def diagnose(self) -> Dict:
        """
        Analyzes simulation results and provides expert engineering judgment.
        """
        # 1. Modal Diagnosis
        modal = self.system.compute_modal_properties()
        t1 = modal["periods"][0]
        participation_1 = modal["meff_percentage"][0]
        
        diagnosis_lines = []
        
        # Flexibility Check
        if t1 > 1.2:
            diagnosis_lines.append(f"• Sistema flexible (T1 = {t1:.2f} s).")
        elif t1 < 0.4:
            diagnosis_lines.append(f"• Sistema muy rígido (T1 = {t1:.2f} s).")
        else:
            diagnosis_lines.append(f"• Rigidez estructural adecuada (T1 = {t1:.2f} s).")
            
        # Mode Dominance
        if participation_1 > 75:
            diagnosis_lines.append(f"• Dominio claro del primer modo ({participation_1:.1f}% de masa).")
        else:
            diagnosis_lines.append(f"• Contribución significativa de modos superiores ({100 - participation_1:.1f}% de masa).")
            
        # Response Diagnosis
        summary = self.results.get_max_summary()
        max_drift = summary["max_drift"]
        crit_story = summary["critical_story_drift"]
        
        if max_drift > 0.01: # 1% limit (NSR-10 approx)
            diagnosis_lines.append(f"• Riesgo de derivas excesivas ({max_drift*100:.2f}%). Supera límites normativos comunes (1%).")
        else:
            diagnosis_lines.append(f"• Derivas dentro de rangos aceptables ({max_drift*100:.2f}%).")
            
        diagnosis_lines.append(f"• Piso crítico por deriva: Nivel {crit_story}.")
        
        # Recommendations
        recommendations = []
        if max_drift > 0.01:
            if crit_story <= 2:
                recommendations.append("Aumentar rigidez en los niveles inferiores (columnas o muros).")
            else:
                recommendations.append("Aumentar rigidez en niveles intermedios/superiores.")
        
        if t1 > 1.5:
            recommendations.append("Evaluar efectos P-Delta debido a la alta flexibilidad.")
            
        return {
            "diagnosis": diagnosis_lines,
            "recommendations": recommendations,
            "summary": summary
        }

    def print_report(self):
        data = self.diagnose()
        print("\n" + "="*50)
        print("   STRUCTURAL DIAGNOSIS ENGINE - SENIOR REPORT")
        print("="*50)
        for line in data["diagnosis"]:
            print(line)
        
        if data["recommendations"]:
            print("\nRECOMENDACIONES TÉCNICAS:")
            for rec in data["recommendations"]:
                print(f"  - {rec}")
        print("="*50 + "\n")
