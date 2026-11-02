import type {
  DiscreteMesh,
  EarthquakeSimulationResult,
  MemberSectionProps,
  StructuralComponents,
} from "../data-model.ts";

// Embedded binary of ./cpp/built/frameSolver.wasm so WebAssembly.instantiate
// works identically in Vite browser bundles and Node/Vitest without network I/O.
const FRAME_SOLVER_WASM_BASE64 =
  "AGFzbQEAAAABEgJgBnx8fHx8fAF8YAN8fHwBfAMDAgABBzUCGW5ld21hcmtFZmZlY3RpdmVTdGlmZm5lc3MAABViZWFtRmxleHVyYWxTdGlmZm5lc3MAAQo5AhwAIAAgASAEIAOiIAOio6AgAiAFoiAEIAOio6ALGgBEAAAAAAAAKEAgAKIgAaIgAiACoiACoqML";

export interface WasmKernelExports {
  newmarkEffectiveStiffness: (
    k: number,
    m: number,
    c: number,
    dt: number,
    beta: number,
    gamma: number,
  ) => number;
  beamFlexuralStiffness: (E: number, I: number, L: number) => number;
}

let cachedWasmExports: WasmKernelExports | null = null;

function decodeBase64ToBytes(b64: string): Uint8Array {
  if (typeof Buffer !== "undefined") {
    return new Uint8Array(Buffer.from(b64, "base64"));
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export async function initWasmKernel(): Promise<WasmKernelExports> {
  if (cachedWasmExports) return cachedWasmExports;
  const bytes = decodeBase64ToBytes(FRAME_SOLVER_WASM_BASE64);
  const { instance } = await WebAssembly.instantiate(bytes.buffer as ArrayBuffer);
  cachedWasmExports = instance.exports as unknown as WasmKernelExports;
  return cachedWasmExports;
}

export function getWasmKernelSync(): WasmKernelExports {
  if (cachedWasmExports) return cachedWasmExports;
  const bytes = decodeBase64ToBytes(FRAME_SOLVER_WASM_BASE64);
  const mod = new WebAssembly.Module(bytes.buffer as ArrayBuffer);
  const instance = new WebAssembly.Instance(mod);
  cachedWasmExports = instance.exports as unknown as WasmKernelExports;
  return cachedWasmExports;
}

/**
 * Dense Gaussian elimination with partial pivoting for A * x = b
 */
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxVal = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const val = Math.abs(M[row][col]);
      if (val > maxVal) {
        maxVal = val;
        pivot = row;
      }
    }
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-14) continue;

    for (let row = col + 1; row < n; row++) {
      const factor = M[row][col] / diag;
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) {
        M[row][j] -= factor * M[col][j];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let row = n - 1; row >= 0; row--) {
    let sum = M[row][n];
    for (let j = row + 1; j < n; j++) {
      sum -= M[row][j] * x[j];
    }
    const diag = M[row][row];
    x[row] = Math.abs(diag) > 1e-14 ? sum / diag : 0;
  }
  return x;
}

/**
 * Solves the linear seismic response of the subdivided 2D/3D frame using:
 *   - GeometryMapping (`pointToNodes` and `lineToElements`)
 *   - WebAssembly kernel (`beamFlexuralStiffness` and `newmarkEffectiveStiffness`)
 *   - Constant-average-acceleration Newmark-beta (beta=0.25, gamma=0.50)
 *   - Rayleigh viscous damping C = a0 * M + a1 * K
 */
export function solveFrameEarthquakeWasm({
  mesh,
  components,
  groundAcceleration,
  dt,
  dampingRatio = 0.05,
}: {
  mesh: DiscreteMesh;
  components: StructuralComponents;
  groundAcceleration: number[];
  dt: number;
  dampingRatio?: number;
}): EarthquakeSimulationResult {
  const kernel = getWasmKernelSync();
  const { nodes, elements, geometryMapping } = mesh;
  const nNodes = nodes.length;
  const nDof = 3 * nNodes; // [ux, uz, ry] per node in X-Z frame plane

  const K: number[][] = Array.from({ length: nDof }, () =>
    new Array<number>(nDof).fill(0),
  );
  const M = new Array<number>(nDof).fill(0);

  const defaultSection: MemberSectionProps = {
    elasticityMPa: 32836,
    areaCm2: 625,
    inertiaCm4: 32552,
    densityKgM3: 2500,
    momentCapacityKNm: 120,
  };

  interface ElemMeta {
    na: number;
    nb: number;
    L: number;
    cos: number;
    sin: number;
    E: number;
    A: number;
    I: number;
    lineId: number;
    momentCapNm: number;
  }
  const elemMetas: ElemMeta[] = [];

  for (const [lineId, elemIndices] of geometryMapping.lineToElements.entries()) {
    const sec = components.sections.get(lineId) ?? defaultSection;
    const E = sec.elasticityMPa * 1e6; // Pa
    const A = sec.areaCm2 * 1e-4; // m^2
    const I = sec.inertiaCm4 * 1e-8; // m^4
    const rho = sec.densityKgM3;
    const momentCapNm = sec.momentCapacityKNm * 1e3;

    for (const eIdx of elemIndices) {
      const [na, nb] = elements[eIdx];
      const ca = nodes[na];
      const cb = nodes[nb];
      const dx = cb[0] - ca[0];
      const dz = cb[2] - ca[2];
      const L = Math.hypot(dx, dz) || 1.0;
      const c = dx / L;
      const s = dz / L;

      elemMetas.push({
        na,
        nb,
        L,
        cos: c,
        sin: s,
        E,
        A,
        I,
        lineId,
        momentCapNm,
      });

      const eaL = (E * A) / L;
      const k12 = kernel.beamFlexuralStiffness(E, I, L); // 12*E*I/L^3 via WASM
      const k6 = (6 * E * I) / (L * L);
      const k4 = (4 * E * I) / L;
      const k2 = (2 * E * I) / L;

      const kLoc = [
        [eaL, 0, 0, -eaL, 0, 0],
        [0, k12, k6, 0, -k12, k6],
        [0, k6, k4, 0, -k6, k2],
        [-eaL, 0, 0, eaL, 0, 0],
        [0, -k12, -k6, 0, k12, -k6],
        [0, k6, k2, 0, -k6, k4],
      ];

      const T = [
        [c, s, 0, 0, 0, 0],
        [-s, c, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, c, s, 0],
        [0, 0, 0, -s, c, 0],
        [0, 0, 0, 0, 0, 1],
      ];

      // K_g = T^T * kLoc * T
      const dofs = [3 * na, 3 * na + 1, 3 * na + 2, 3 * nb, 3 * nb + 1, 3 * nb + 2];
      for (let i = 0; i < 6; i++) {
        for (let j = 0; j < 6; j++) {
          let sum = 0;
          for (let p = 0; p < 6; p++) {
            for (let q = 0; q < 6; q++) {
              sum += T[p][i] * kLoc[p][q] * T[q][j];
            }
          }
          K[dofs[i]][dofs[j]] += sum;
        }
      }

      const mElem = rho * A * L;
      M[3 * na] += 0.5 * mElem;
      M[3 * na + 1] += 0.5 * mElem;
      M[3 * nb] += 0.5 * mElem;
      M[3 * nb + 1] += 0.5 * mElem;
    }
  }

  // Map semantic floor masses via pointToNodes
  for (const [ptId, massKg] of components.nodalMassesKg.entries()) {
    const nodeIdx = geometryMapping.pointToNodes.get(ptId);
    if (nodeIdx !== undefined) {
      M[3 * nodeIdx] += massKg;
      M[3 * nodeIdx + 1] += massKg;
    }
  }

  // Rotational inertia regularization
  for (let i = 0; i < nNodes; i++) {
    if (M[3 * i + 2] < 1.0) M[3 * i + 2] = 1.0;
  }

  // Map semantic supports via pointToNodes
  const fixedSet = new Set<number>();
  for (const [ptId, flags] of components.supports.entries()) {
    const nodeIdx = geometryMapping.pointToNodes.get(ptId);
    if (nodeIdx !== undefined) {
      if (flags[0]) fixedSet.add(3 * nodeIdx);
      if (flags[1]) fixedSet.add(3 * nodeIdx + 1);
      if (flags[2]) fixedSet.add(3 * nodeIdx + 2);
    }
  }

  const free: number[] = [];
  for (let i = 0; i < nDof; i++) {
    if (!fixedSet.has(i)) free.push(i);
  }
  const nFree = free.length;

  // Estimate fundamental frequency w1 via Rayleigh quotient on lateral DOFs
  const uTrial = new Array<number>(nFree).fill(0);
  for (let i = 0; i < nFree; i++) {
    const g = free[i];
    if (g % 3 === 0) {
      const nodeIdx = Math.floor(g / 3);
      uTrial[i] = nodes[nodeIdx][2]; // proportional to height Z
    }
  }
  let num = 0;
  let den = 0;
  for (let i = 0; i < nFree; i++) {
    den += M[free[i]] * uTrial[i] * uTrial[i];
    for (let j = 0; j < nFree; j++) {
      num += uTrial[i] * K[free[i]][free[j]] * uTrial[j];
    }
  }
  const w1 = den > 0 && num > 0 ? Math.sqrt(num / den) : 8.5;
  const w2 = 3.0 * w1;
  const zeta = Math.max(0, dampingRatio);
  const a0 = (2 * zeta * w1 * w2) / (w1 + w2);
  const a1 = (2 * zeta) / (w1 + w2);

  // Constant-average-acceleration Newmark-beta (beta=0.25, gamma=0.50)
  const beta = 0.25;
  const gamma = 0.5;
  const c0 = 1.0 / (beta * dt * dt);
  const c1 = gamma / (beta * dt);
  const c2 = 1.0 / (beta * dt);
  const c3 = 1.0 / (2.0 * beta) - 1.0;
  const c4 = gamma / beta - 1.0;
  const c5 = dt * (gamma / (2.0 * beta) - 1.0);

  const K_eff: number[][] = Array.from({ length: nFree }, (_, i) =>
    Array.from({ length: nFree }, (__, j) => {
      const gi = free[i];
      const gj = free[j];
      const kij = K[gi][gj];
      const mij = i === j ? M[gi] : 0;
      const cij = a0 * mij + a1 * kij;
      return kernel.newmarkEffectiveStiffness(kij, mij, cij, dt, beta, gamma);
    }),
  );

  let uF = new Array<number>(nFree).fill(0);
  let vF = new Array<number>(nFree).fill(0);
  let aF = free.map((gi) =>
    gi % 3 === 0 && groundAcceleration.length > 0 ? -groundAcceleration[0] : 0,
  );

  const topNodeIdx = nodes.reduce(
    (best, n, idx) => (n[2] > nodes[best][2] ? idx : best),
    0,
  );

  const frames: number[][] = [];
  const times: number[] = [];
  const topUxM: number[] = [];
  const baseShearKN: number[] = [];
  const peakMomentPerLine = new Map<number, number>();

  for (let step = 0; step < groundAcceleration.length; step++) {
    if (step > 0) {
      const ag = groundAcceleration[step];
      const rhs = new Array<number>(nFree).fill(0);

      for (let i = 0; i < nFree; i++) {
        const gi = free[i];
        const mi = M[gi];
        const fEq = gi % 3 === 0 ? -mi * ag : 0;
        const mTerm = mi * (c0 * uF[i] + c2 * vF[i] + c3 * aF[i]);

        let cTerm = a0 * mi * (c1 * uF[i] + c4 * vF[i] + c5 * aF[i]);
        for (let j = 0; j < nFree; j++) {
          const gj = free[j];
          cTerm += a1 * K[gi][gj] * (c1 * uF[j] + c4 * vF[j] + c5 * aF[j]);
        }
        rhs[i] = fEq + mTerm + cTerm;
      }

      const uNext = solveLinearSystem(K_eff, rhs);
      const aNext = uNext.map((un, i) => c0 * (un - uF[i]) - c2 * vF[i] - c3 * aF[i]);
      const vNext = vF.map((vn, i) => vn + dt * ((1 - gamma) * aF[i] + gamma * aNext[i]));
      uF = uNext;
      vF = vNext;
      aF = aNext;
    }

    const uFull = new Array<number>(nDof).fill(0);
    for (let i = 0; i < nFree; i++) uFull[free[i]] = uF[i];

    const posFlat: number[] = [];
    for (let n = 0; n < nNodes; n++) {
      posFlat.push(
        nodes[n][0] + uFull[3 * n],
        nodes[n][1],
        nodes[n][2] + uFull[3 * n + 1],
      );
    }
    frames.push(posFlat);
    times.push(Number((step * dt).toFixed(4)));
    topUxM.push(uFull[3 * topNodeIdx]);

    // Base shear V_b [kN] at supported points
    let vbN = 0;
    for (const ptId of components.supports.keys()) {
      const suppNode = geometryMapping.pointToNodes.get(ptId);
      if (suppNode !== undefined) {
        const rowDof = 3 * suppNode;
        for (let j = 0; j < nDof; j++) {
          vbN += K[rowDof][j] * uFull[j];
        }
      }
    }
    baseShearKN.push(vbN / 1000.0);

    // Internal bending moment check on each finite element mapped back to its semantic line
    for (const em of elemMetas) {
      const u1 = uFull[3 * em.na];
      const w1n = uFull[3 * em.na + 1];
      const th1 = uFull[3 * em.na + 2];
      const u2 = uFull[3 * em.nb];
      const w2n = uFull[3 * em.nb + 1];
      const th2 = uFull[3 * em.nb + 2];

      const v1Loc = -em.sin * u1 + em.cos * w1n;
      const v2Loc = -em.sin * u2 + em.cos * w2n;
      const k6 = (6 * em.E * em.I) / (em.L * em.L);
      const k4 = (4 * em.E * em.I) / em.L;
      const k2 = (2 * em.E * em.I) / em.L;

      const mA = Math.abs(k6 * v1Loc + k4 * th1 - k6 * v2Loc + k2 * th2);
      const mB = Math.abs(k6 * v1Loc + k2 * th1 - k6 * v2Loc + k4 * th2);
      const util = Math.max(mA, mB) / Math.max(em.momentCapNm, 1.0);
      const prev = peakMomentPerLine.get(em.lineId) ?? 0;
      if (util > prev) peakMomentPerLine.set(em.lineId, util);
    }
  }

  return {
    engine: "wasm-local",
    fundamentalPeriodS: Number(((2 * Math.PI) / w1).toFixed(4)),
    times,
    frames,
    topUxM,
    baseShearKN,
    lineUtilization: peakMomentPerLine,
  };
}
