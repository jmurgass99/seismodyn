import { describe, expect, it } from "vitest";
import type { SemanticGeometry, StructuralComponents } from "../data-model";
import { getMesh } from "../mesh/getMesh";
import {
  getWasmKernelSync,
  initWasmKernel,
  solveFrameEarthquakeWasm,
} from "../solver/wasmSolver";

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

describe("SeismoDyn Web — GeometryMapping + WebAssembly Newmark-beta Solver", () => {
  it("preserves semantic pointToNodes and lineToElements across mesh divisions", () => {
    const mesh1 = getMesh(sampleGeometry, 1);
    const mesh5 = getMesh(sampleGeometry, 5);

    expect(mesh1.nodes.length).toBe(6);
    expect(mesh1.elements.length).toBe(6);

    // 6 semantic points + 6 lines * 4 interior nodes = 30 nodes, 30 elements
    expect(mesh5.nodes.length).toBe(30);
    expect(mesh5.elements.length).toBe(30);
    expect(mesh5.geometryMapping.pointToNodes.get(5)).toBeDefined();
    expect(mesh5.geometryMapping.lineToElements.get(1)?.length).toBe(5);
  });

  it("executes native WebAssembly stiffness and Newmark effective stiffness kernels", async () => {
    const kernel = await initWasmKernel();
    const k12 = kernel.beamFlexuralStiffness(200e9, 1e-4, 3.0);
    expect(k12).toBeCloseTo((12 * 200e9 * 1e-4) / 27.0, 2);

    const kEff = getWasmKernelSync().newmarkEffectiveStiffness(
      1000.0,
      10.0,
      5.0,
      0.02,
      0.25,
      0.5,
    );
    // 1000 + 10/(0.25*0.0004) + 5*0.5/(0.25*0.02) = 1000 + 100000 + 500 = 101500
    expect(kEff).toBeCloseTo(101500.0, 3);
  });

  it("solves Newmark-beta seismic response with Rayleigh damping and base shear", () => {
    const mesh = getMesh(sampleGeometry, 3);
    const ag = Array.from({ length: 40 }, (_, i) =>
      2.5 * Math.sin((2 * Math.PI * i) / 15),
    );
    const res = solveFrameEarthquakeWasm({
      mesh,
      components: sampleComponents,
      groundAcceleration: ag,
      dt: 0.02,
      dampingRatio: 0.05,
    });

    expect(res.engine).toBe("wasm-local");
    expect(res.frames.length).toBe(40);
    expect(res.fundamentalPeriodS).toBeGreaterThan(0.05);
    expect(Math.max(...res.topUxM.map(Math.abs))).toBeGreaterThan(1e-4);
    expect(Math.max(...res.baseShearKN.map(Math.abs))).toBeGreaterThan(1.0);
    expect(res.lineUtilization.get(1)).toBeGreaterThan(0);
  });
});
