import assert from "node:assert/strict";
import type { SemanticGeometry, StructuralComponents } from "../data-model.ts";
import { getMesh } from "../mesh/getMesh.ts";
import {
  getWasmKernelSync,
  initWasmKernel,
  solveFrameEarthquakeWasm,
} from "../solver/wasmSolver.ts";

const sampleGeometry: SemanticGeometry = {
  points: new Map([
    [1, [2.5, 0, 0]],
    [2, [7.5, 0, 0]],
    [3, [2.5, 0, 3]],
    [4, [7.5, 0, 3]],
    [5, [2.5, 0, 6]],
    [6, [7.5, 0, 6]],
  ]),
  lines: new Map([
    [1, [1, 3]],
    [2, [3, 5]],
    [3, [2, 4]],
    [4, [4, 6]],
    [5, [3, 4]],
    [6, [5, 6]],
  ]),
};

const sampleComponents: StructuralComponents = {
  supports: new Map([
    [1, [true, true, true]],
    [2, [true, true, true]],
  ]),
  nodalMassesKg: new Map([
    [3, 7650],
    [4, 7650],
    [5, 7650],
    [6, 7650],
  ]),
  sections: new Map(),
  divisions: 4,
};

// 1. Semantic to discrete mesh mapping
const mesh1 = getMesh(sampleGeometry, 1);
const mesh5 = getMesh(sampleGeometry, 5);

assert.equal(mesh1.nodes.length, 6);
assert.equal(mesh1.elements.length, 6);
assert.equal(mesh5.nodes.length, 30);
assert.equal(mesh5.elements.length, 30);
assert.ok(mesh5.geometryMapping.pointToNodes.has(5));
assert.equal(mesh5.geometryMapping.lineToElements.get(1)?.length, 5);

// 2. WASM kernel execution
const kernel = await initWasmKernel();
const k12 = kernel.beamFlexuralStiffness(200e9, 1e-4, 3.0);
assert.ok(Math.abs(k12 - (12 * 200e9 * 1e-4) / 27.0) < 1e-2);

const kEff = getWasmKernelSync().newmarkEffectiveStiffness(
  1000.0,
  10.0,
  5.0,
  0.02,
  0.25,
  0.5
);
assert.ok(Math.abs(kEff - 101500.0) < 1e-2);

// 3. Newmark-beta frame earthquake simulation
const mesh = getMesh(sampleGeometry, 3);
const ag = Array.from({ length: 40 }, (_, i) =>
  2.5 * Math.sin((2 * Math.PI * i) / 15)
);
const res = solveFrameEarthquakeWasm({
  mesh,
  components: sampleComponents,
  groundAcceleration: ag,
  dt: 0.02,
  dampingRatio: 0.05,
});

assert.equal(res.engine, "wasm-local");
assert.equal(res.frames.length, 40);
assert.ok(res.fundamentalPeriodS > 0.05);
assert.ok(Math.max(...res.topUxM.map(Math.abs)) > 1e-4);
assert.ok(Math.max(...res.baseShearKN.map(Math.abs)) > 1.0);

console.log(
  `SeismoDyn WASM test OK: T_0=${res.fundamentalPeriodS.toFixed(2)} s, V_base_max=${Math.max(...res.baseShearKN.map(Math.abs)).toFixed(1)} kN`
);
