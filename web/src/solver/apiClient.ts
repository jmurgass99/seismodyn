import type {
  DiscreteMesh,
  EarthquakeSimulationResult,
  SemanticGeometry,
  StructuralComponents,
} from "../data-model";
import { solveFrameEarthquakeWasm } from "./wasmSolver";

/**
 * Hybrid solver dispatcher:
 * - In "wasm-local" mode, executes immediately in the browser via WebAssembly + Newmark-beta.
 * - In "fastapi-python" mode, queries POST /api/dynamics/frame-earthquake on the Python backend
 *   and transparently falls back to the local WASM engine if the Python server is offline.
 */
export async function runHybridEarthquakeAnalysis({
  mode,
  apiUrl,
  geometry,
  mesh,
  components,
  groundAcceleration,
  dt,
  dampingRatio,
}: {
  mode: "wasm-local" | "fastapi-python";
  apiUrl: string;
  geometry: SemanticGeometry;
  mesh: DiscreteMesh;
  components: StructuralComponents;
  groundAcceleration: number[];
  dt: number;
  dampingRatio: number;
}): Promise<EarthquakeSimulationResult> {
  if (mode === "fastapi-python") {
    try {
      const pointsObj: Record<string, [number, number, number]> = {};
      geometry.points.forEach((v, k) => (pointsObj[String(k)] = v));

      const linesObj: Record<string, [number, number]> = {};
      geometry.lines.forEach((v, k) => (linesObj[String(k)] = v));

      const supportsObj: Record<string, [boolean, boolean, boolean]> = {};
      components.supports.forEach((v, k) => (supportsObj[String(k)] = v));

      const massesObj: Record<string, number> = {};
      components.nodalMassesKg.forEach((v, k) => (massesObj[String(k)] = v));

      const resp = await fetch(`${apiUrl.replace(/\/$/, "")}/api/dynamics/frame-earthquake`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          points: pointsObj,
          lines: linesObj,
          supports: supportsObj,
          nodal_masses_kg: massesObj,
          divisions: components.divisions,
          dt,
          damping_ratio: dampingRatio,
          ground_acceleration: groundAcceleration,
        }),
      });

      if (resp.ok) {
        const data = await resp.json();
        const utilMap = new Map<number, number>();
        if (data.line_utilization) {
          for (const [k, v] of Object.entries(data.line_utilization)) {
            utilMap.set(Number(k), Number(v));
          }
        }
        return {
          engine: "fastapi-python",
          fundamentalPeriodS: Number(data.fundamental_period_s ?? 0.5),
          times: data.times ?? [],
          frames: data.frames ?? [],
          topUxM: data.top_ux_m ?? [],
          baseShearKN: data.base_shear_kN ?? [],
          lineUtilization: utilMap,
        };
      }
    } catch {
      // Fallback to local WASM solver when Python FastAPI server is not running
    }
  }

  return solveFrameEarthquakeWasm({
    mesh,
    components,
    groundAcceleration,
    dt,
    dampingRatio,
  });
}
