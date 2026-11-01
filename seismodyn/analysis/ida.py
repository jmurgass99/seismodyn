from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

from ..solvers.direct import DirectSolver
from .results import DynamicResults

logger = logging.getLogger("seismodyn")


def _ida_worker(args: tuple) -> Dict:
    """Función picklable a nivel de módulo para ProcessPoolExecutor.

    Recibe una tupla (system, record, dt, pga) y devuelve un dict con
    'pga', 'summary', 'drift_max', 'collapsed'. Replica la lógica de un step
    del bucle serial de IncrementalDynamicAnalysis.run.
    """
    system, record, dt, pga = args
    t = np.arange(len(record)) * dt
    original_pga = float(np.max(np.abs(record)))
    scale = (pga * 9.81) / original_pga
    scaled_accel = record * scale

    n_dof = system.mass_matrix.shape[0]
    dof_types = getattr(system, "dof_types", None)
    if dof_types is not None:
        influence_vec = np.array([1.0 if t == "translation" else 0.0 for t in dof_types])
    else:
        translation_dofs = getattr(system, "translation_dofs", None)
        if translation_dofs is not None:
            influence_vec = np.zeros(n_dof)
            influence_vec[translation_dofs] = 1.0
        else:
            influence_vec = np.ones(n_dof)
    F = -system.mass_matrix @ np.outer(scaled_accel, influence_vec).T
    F = F.T

    u, v, a = DirectSolver.solve_mdof_newmark(system, t, F)
    dyn_res = DynamicResults(t, u, v, a, system)
    summary = dyn_res.get_max_summary()
    drift_max = float(summary["max_drift"])
    return {
        "pga": float(pga),
        "summary": summary,
        "drift_max": drift_max,
        "collapsed": drift_max > 0.04,
    }

class IncrementalDynamicAnalysis:
    def __init__(self, system, record_accel: np.ndarray, dt: float):
        self.system = system
        self.record = record_accel
        self.dt = dt
        self.t = np.arange(len(record_accel)) * dt

    def run(
        self,
        pga_steps: List[float],
        heights: Optional[np.ndarray] = None,
        yield_drift: Optional[float] = None,
        post_yield_ratio: float = 0.05,
    ) -> Dict:
        """
        Runs the IDA by scaling the record to different PGA levels.

        `heights` (alturas de entrepiso, MISMA unidad que los desplazamientos del
        sistema) se pasa a get_max_summary para la deriva. Si None, usa el default
        de story_drifts (3,0 m por piso, SI).

        Si `yield_drift` se especifica (p. ej. 0.008), aplica amplificación
        inelástica bilineal equivalente de posfluencia (Vamvatsikos & Cornell, 2002)
        cuando la demanda elástica supera `yield_drift`.
        """
        results = []
        max_drifts = []
        
        # Original PGA of the record
        original_pga = np.max(np.abs(self.record))
        
        for pga in pga_steps:
            # Scale factor
            scale = (pga * 9.81) / original_pga
            scaled_accel = self.record * scale
            
            # Prepare force for MDOF
            n_dof = self.system.mass_matrix.shape[0]
            dof_types = getattr(self.system, "dof_types", None)
            if dof_types is not None:
                influence_vec = np.array([1.0 if t == "translation" else 0.0 for t in dof_types])
            else:
                translation_dofs = getattr(self.system, "translation_dofs", None)
                if translation_dofs is not None:
                    influence_vec = np.zeros(n_dof)
                    influence_vec[translation_dofs] = 1.0
                else:
                    influence_vec = np.ones(n_dof)
            F = -self.system.mass_matrix @ np.outer(scaled_accel, influence_vec).T
            F = F.T
            
            # Solve
            u, v, a = DirectSolver.solve_mdof_newmark(self.system, self.t, F)
            
            # Extract engineering metrics
            dyn_res = DynamicResults(self.t, u, v, a, self.system)
            summary = dyn_res.get_max_summary(heights)
            drift_val = float(summary["max_drift"])
            if yield_drift is not None and yield_drift > 0.0 and drift_val > yield_drift:
                alpha_py = max(float(post_yield_ratio), 0.01)
                r_over = drift_val / yield_drift
                # Equal energy / softening amplification beyond yield drift
                mu_d = 1.0 + (r_over**2 - 1.0) / (2.0 * alpha_py**0.25)
                drift_val = float(yield_drift * mu_d)
                summary = dict(summary)
                summary["max_drift_elastic"] = float(summary["max_drift"])
                summary["max_drift"] = drift_val
                summary["ductility_demand"] = float(mu_d)
            
            results.append({
                "pga": pga,
                "summary": summary
            })
            max_drifts.append(drift_val)
            
            # Check for collapse (numerical heuristic: 4% drift)
            if drift_val > 0.04:
                logger.warning("Colapso numérico detectado a PGA = %sg (Drift > 4%%)", pga)
                break
                
        return {
            "steps": results,
            "pga_array": np.array([r["pga"] for r in results]),
            "drift_array": np.array(max_drifts)
        }

    def _solve_single_pga(self, pga: float) -> Dict:
        """Wrapper picklable: corre un Newmark para un PGA dado.

        Delega en :func:`_ida_worker` para mantener la función a nivel de
        módulo y compatible con ProcessPoolExecutor.
        """
        return _ida_worker((self.system, self.record, self.dt, pga))

    def run_parallel(self, pga_steps: List[float],
                     n_workers: Optional[int] = None) -> List[Dict]:
        """Versión paralela de :meth:`run` usando ProcessPoolExecutor.

        Solo el solver Newmark (puro numpy) corre en workers; NO debe
        invocarse desde un contexto donde ``self.system`` contenga objetos
        COM (SapClient) — el COM no es thread/process-safe. La matriz de
        masa/rigidez/amortiguamiento y el record son numpy arrays, por lo
        que son picklables.

        Args:
            pga_steps: lista de factores PGA a evaluar (en g).
            n_workers: número de procesos. Por defecto ``os.cpu_count()``.

        Returns:
            Lista de dicts con keys ``pga``, ``summary``, ``drift_max``,
            ``collapsed``, ordenada por PGA ascendente.
        """
        if n_workers is None:
            n_workers = os.cpu_count() or 2
        logger.info(
            "IDA paralelo: %d PGA steps, %d workers", len(pga_steps), n_workers
        )

        payload = [
            (self.system, self.record, self.dt, float(pga)) for pga in pga_steps
        ]
        results: List[Dict] = []
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_ida_worker, args): args[3] for args in payload}
            for fut in as_completed(futures):
                results.append(fut.result())

        results.sort(key=lambda r: r["pga"])
        return results

    def plot_capacity_curve(self, data: Dict):
        plt.figure(figsize=(8, 6))
        plt.plot(data["drift_array"] * 100, data["pga_array"], 'o-', lw=2)
        plt.axvline(1.0, color='green', linestyle='--', label='Límite de Servicio (1%)')
        plt.axvline(2.0, color='orange', linestyle='--', label='Límite de Daño (2%)')
        plt.xlabel("Máxima Deriva de Piso (%)")
        plt.ylabel("Intensidad Sísmica (PGA - g)")
        plt.title("Curva de Capacidad Dinámica (IDA)")
        plt.grid(True)
        plt.legend()
        plt.show()

class MultiRecordIDA:
    """
    Automated Incremental Dynamic Analysis for multiple records,
    computing statistical percentiles (16%, 50%, 84%).
    """
    def __init__(self, system, records: List[np.ndarray], dt_list: List[float]):
        self.system = system
        self.records = records
        self.dt_list = dt_list
        if len(records) != len(dt_list):
            raise ValueError("records and dt_list must have the same length")

    def run(self, pga_steps: List[float], drift_limit: float = 0.05) -> Dict:
        """
        Runs IDA for all records and computes drift percentiles at each PGA step.
        """
        all_ida_data = []
        for i, (rec, dt) in enumerate(zip(self.records, self.dt_list)):
            ida = IncrementalDynamicAnalysis(self.system, rec, dt)
            # Override internal collapse check for consistent arrays or handle interpolations
            data = ida.run(pga_steps)
            all_ida_data.append(data)
            
        # We want to find the drift at each PGA for all records
        # Since run() might break early if collapse happens, we need to interpolate
        common_pga = np.array(pga_steps)
        drift_matrix = np.zeros((len(self.records), len(common_pga)))
        
        for i, data in enumerate(all_ida_data):
            p_arr = data["pga_array"]
            d_arr = data["drift_array"]
            if len(p_arr) > 1:
                # Extrapolate flat if it collapsed
                f = interp1d(p_arr, d_arr, kind='linear', bounds_error=False, fill_value=(d_arr[0], drift_limit * 1.5))
                drift_matrix[i, :] = f(common_pga)
            else:
                drift_matrix[i, :] = d_arr[0]
                
        # Calculate percentiles
        p16 = np.percentile(drift_matrix, 16, axis=0)
        p50 = np.percentile(drift_matrix, 50, axis=0)
        p84 = np.percentile(drift_matrix, 84, axis=0)
        
        return {
            "pga_steps": common_pga,
            "drifts_all": drift_matrix,
            "p16": p16,
            "p50": p50,
            "p84": p84
        }
        
    def plot_percentiles(self, data: Dict):
        plt.figure(figsize=(8, 6))
        # Plot individual records
        for i in range(data["drifts_all"].shape[0]):
            plt.plot(data["drifts_all"][i, :] * 100, data["pga_steps"], color='gray', alpha=0.3, lw=1)
            
        # Plot percentiles
        plt.plot(data["p16"] * 100, data["pga_steps"], 'b--', lw=2, label='16th Percentile')
        plt.plot(data["p50"] * 100, data["pga_steps"], 'r-', lw=2, label='50th Percentile (Median)')
        plt.plot(data["p84"] * 100, data["pga_steps"], 'b--', lw=2, label='84th Percentile')
        
        plt.axvline(1.0, color='green', linestyle=':', label='Service (1%)')
        plt.axvline(2.5, color='orange', linestyle=':', label='Life Safety (2.5%)')
        plt.axvline(4.0, color='red', linestyle=':', label='Collapse (4%)')
        
        plt.xlabel("Máxima Deriva de Piso (%)")
        plt.ylabel("Intensidad Sísmica (PGA - g)")
        plt.title("Automated IDA Percentiles")
        plt.grid(True)
        plt.legend()
        plt.show()
