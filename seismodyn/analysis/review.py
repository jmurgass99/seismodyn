import numpy as np
import hashlib
import datetime
from typing import Dict, List
from .results import DynamicResults
from ..seismology.codes import SeismicCode

class TechnicalReview:
    def __init__(self, system, results: DynamicResults, code_params: Dict = None):
        self.system = system
        self.results = results
        self.code_params = code_params
        self.findings = []
        self.warnings = []

    def get_reproducibility_fingerprint(self) -> str:
        """
        Generates a unique hash based on model parameters and results.
        """
        # Collect key data for hashing
        data_str = f"{self.system.mass_matrix.tolist()}"
        data_str += f"{self.system.stiffness_matrix.tolist()}"
        data_str += f"{self.results.t[0]}-{self.results.t[-1]}-{len(self.results.t)}"
        data_str += f"{np.max(np.abs(self.results.u))}"
        
        fingerprint = hashlib.sha256(data_str.encode()).hexdigest()[:16]
        from .._brand import SLUG
        return f"{SLUG.upper()}-FP-{fingerprint.upper()}"

    def check_bad_practices(self) -> List[str]:
        """
        Detects common engineering errors or suspicious results.
        """
        alerts = []
        
        # 1. Time step check (Stability)
        dt = self.results.t[1] - self.results.t[0]
        modal = self.system.compute_modal_properties()
        t_min = np.min(modal["periods"])
        
        if dt > t_min / 10:
            alerts.append(f"⚠ Paso de tiempo (Δt={dt:.4f}s) es grande para el periodo más corto (T_min={t_min:.4f}s). Riesgo de aliasing o inestabilidad.")
            
        # 2. Damping check
        # Assuming Rayleigh damping or similar
        # If damping matrix is too large relative to K
        norm_c = np.linalg.norm(self.system.damping_matrix) if self.system.damping_matrix is not None else 0
        norm_k = np.linalg.norm(self.system.stiffness_matrix)
        
        if norm_c > 0.5 * norm_k:
            alerts.append("⚠ Amortiguamiento inusualmente alto detectado. Verificar supuestos de disipación de energía.")
            
        # 3. Mode participation
        meff_total = np.sum(modal["meff_percentage"])
        if meff_total < 90:
            alerts.append(f"⚠ Masa participativa acumulada ({meff_total:.1f}%) inferior al 90% normativo.")
            
        self.warnings = alerts
        return alerts

    def compare_against_code(self, code_name: str = "NSR-10"):
        """
        Contrasts simulation results with normative requirements.
        """
        checks = []
        modal = self.system.compute_modal_properties()
        t1 = modal["periods"][0]
        summary = self.results.get_max_summary()
        
        if code_name == "NSR-10" and self.code_params:
            from ..seismology.codes import SeismicCode
            # Get design spectrum
            p, sa_design = SeismicCode.nsr10_spectrum(**self.code_params)
            sa_t1 = np.interp(t1, p, sa_design)
            
            # Check Drift Limit (usually 1.0% for concrete buildings in NSR-10)
            drift_limit = 0.01
            if summary["max_drift"] <= drift_limit:
                checks.append(f"✔ Deriva máxima ({summary['max_drift']*100:.2f}%) cumple con el límite normativo (1.0%).")
            else:
                checks.append(f"❌ Deriva máxima ({summary['max_drift']*100:.2f}%) EXCEDE el límite normativo (1.0%).")
                
            # Check Pseudo-acceleration
            # Average PSA from record vs Design PSA
            # (Simplified comparison for this implementation)
            checks.append(f"• Sa_diseño(T1) = {sa_t1:.3f}g")
            
        self.findings = checks
        return checks

    def generate_audit_text(self) -> str:
        from .._brand import NAME
        fingerprint = self.get_reproducibility_fingerprint()
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

        report = f"""
==================================================
   INFORME DE AUDITORÍA TÉCNICA - {NAME}
==================================================
Fecha de Revisión: {now}
Fingerprint: {fingerprint}

1. ALCANCE DE LA REVISIÓN
   Verificación de modelo dinámico MDOF y respuesta en el tiempo.
   Metodología: Newmark-Beta (Integración Directa).

2. VERIFICACIÓN DE MODELO
   - Masa Total: {np.sum(np.diag(self.system.mass_matrix))/1000:.2f} Ton
   - Modos verificados: {len(self.system.mass_matrix)}
   - Participación de masa acumulada: {np.sum(self.system.compute_modal_properties()["meff_percentage"]):.1f}%

3. HALLAZGOS TÉCNICOS
"""
        for f in self.findings:
            report += f"   {f}\n"
            
        report += "\n4. ALERTAS DE BUENAS PRÁCTICAS\n"
        if not self.warnings:
            report += "   ✔ No se detectaron anomalías en los supuestos numéricos.\n"
        for w in self.warnings:
            report += f"   {w}\n"
            
        report += f"""
5. CONCLUSIÓN TÉCNICA
   El análisis presenta un nivel de reproducibilidad {fingerprint}. 
   {'Se recomienda revisión de las alertas detectadas.' if self.warnings else 'El modelo es técnicamente defendible.'}

==================================================
"""
        return report
