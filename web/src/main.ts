import van from "vanjs-core";
import type {
  DiscreteMesh,
  SemanticGeometry,
  StructuralComponents,
} from "./data-model";
import { getMesh } from "./mesh/getMesh";
import { runHybridEarthquakeAnalysis } from "./solver/apiClient";
import { initWasmKernel } from "./solver/wasmSolver";
import { getGraphs } from "./ui/getGraphs";
import { getPlaybackBar } from "./ui/getPlaybackBar";
import { getViewer3D } from "./viewer/getViewer3D";

const { div, h2, h3, input, label, option, select, span } = van.tags;

await initWasmKernel();

function generateSignal(preset: string, dt: number, durationS = 12): number[] {
  const n = Math.floor(durationS / dt) + 1;
  const out = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const t = i * dt;
    if (preset === "el-centro") {
      // Multi-harmonic non-stationary El Centro 1940 NS envelope representation
      const env = Math.pow(t / 2.2, 1.4) * Math.exp(1 - t / 2.2);
      out[i] =
        3.12 *
        env *
        (0.55 * Math.sin(2 * Math.PI * 2.1 * t) +
          0.32 * Math.sin(2 * Math.PI * 3.7 * t + 0.6) +
          0.25 * Math.cos(2 * Math.PI * 1.35 * t));
    } else if (preset === "ricker-pulse") {
      const tp = 1.6;
      const fp = 1.4;
      const a = Math.PI * fp * (t - tp);
      const a2 = a * a;
      out[i] = 4.2 * (1 - 2 * a2) * Math.exp(-a2);
    } else {
      // Harmonic resonance sweep
      out[i] = t <= 8 ? 2.5 * Math.sin(2 * Math.PI * 1.85 * t) : 0;
    }
  }
  return out;
}

// 1. Semantic 3-story frame geometry
const geometry = van.state<SemanticGeometry>({
  points: new Map([
    [1, [2.5, 0, 0]],
    [2, [7.5, 0, 0]],
    [3, [2.5, 0, 3]],
    [4, [7.5, 0, 3]],
    [5, [2.5, 0, 6]],
    [6, [7.5, 0, 6]],
    [7, [2.5, 0, 9]],
    [8, [7.5, 0, 9]],
  ]),
  lines: new Map([
    [1, [1, 3]],
    [2, [3, 5]],
    [3, [5, 7]],
    [4, [2, 4]],
    [5, [4, 6]],
    [6, [6, 8]],
    [7, [3, 4]],
    [8, [5, 6]],
    [9, [7, 8]],
  ]),
});

// 2. Reactive parameters
const divisions = van.state(5);
const floorMassKg = van.state(7650);
const dampingRatio = van.state(0.05);
const signalPreset = van.state("el-centro");
const solverMode = van.state<"wasm-local" | "fastapi-python">("wasm-local");
const apiUrl = van.state("http://127.0.0.1:8000");
const deformationScale = van.state(25);

const components = van.state<StructuralComponents>({
  supports: new Map([
    [1, [true, true, true]],
    [2, [true, true, true]],
  ]),
  nodalMassesKg: new Map([
    [3, 7650],
    [4, 7650],
    [5, 7650],
    [6, 7650],
    [7, 7650],
    [8, 7650],
  ]),
  sections: new Map(),
  divisions: 5,
});

// 3. Discrete FE mesh with GeometryMapping (`pointToNodes` & `lineToElements`)
const mesh = van.state<DiscreteMesh>(getMesh(geometry.val, divisions.val));
const times = van.state<number[]>([]);
const groundAcc = van.state<number[]>([]);
const frames = van.state<number[][]>([]);
const topUxM = van.state<number[]>([]);
const baseShearKN = van.state<number[]>([]);
const lineUtilization = van.state<Map<number, number>>(new Map());
const currentFrame = van.state(0);
const currentPositions = van.state<number[]>([]);
const isPlaying = van.state(false);
const activeEngine = van.state("wasm-local");
const fundamentalPeriodS = van.state(0.45);

van.derive(() => {
  const mKg = floorMassKg.val;
  const divCount = divisions.val;
  components.val = {
    ...components.val,
    divisions: divCount,
    nodalMassesKg: new Map([
      [3, mKg],
      [4, mKg],
      [5, mKg],
      [6, mKg],
      [7, mKg],
      [8, mKg],
    ]),
  };
  mesh.val = getMesh(geometry.val, divCount);
});

van.derive(() => {
  const dt = 0.02;
  const ag = generateSignal(signalPreset.val, dt, 12);
  groundAcc.val = ag;

  runHybridEarthquakeAnalysis({
    mode: solverMode.val,
    apiUrl: apiUrl.val,
    geometry: geometry.val,
    mesh: mesh.val,
    components: components.val,
    groundAcceleration: ag,
    dt,
    dampingRatio: dampingRatio.val,
  }).then((res) => {
    activeEngine.val = res.engine;
    fundamentalPeriodS.val = res.fundamentalPeriodS;
    times.val = res.times;
    frames.val = res.frames;
    topUxM.val = res.topUxM;
    baseShearKN.val = res.baseShearKN;
    lineUtilization.val = res.lineUtilization;
    currentFrame.val = 0;
  });
});

van.derive(() => {
  const f = frames.val;
  const idx = currentFrame.val;
  if (f.length > 0 && idx < f.length) {
    currentPositions.val = f[idx];
  }
});

let timer: ReturnType<typeof setInterval> | null = null;
van.derive(() => {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
  if (!isPlaying.val || frames.val.length === 0) return;
  timer = setInterval(() => {
    const next = currentFrame.val + 1;
    if (next >= frames.val.length) {
      isPlaying.val = false;
    } else {
      currentFrame.val = next;
    }
  }, 30);
});

// Sidebar controls
const sidebar = div(
  { class: "sd-sidebar" },
  h2({ style: "font-size: 1.05rem; font-weight: 700;" }, "SeismoDyn 3D — Pórtico Sísmico"),
  div(
    { class: "sd-card" },
    h3("Malla Semántica (GeometryMapping)"),
    div(
      { class: "sd-row" },
      label("Divisiones por barra:"),
      input({
        type: "number",
        min: "1",
        max: "10",
        value: () => String(divisions.val),
        oninput: (e: Event) =>
          (divisions.val = Math.max(1, Math.min(10, Number((e.target as HTMLInputElement).value) || 1))),
      }),
    ),
    div(
      { class: "sd-row" },
      label("Nudos / Elementos MEF:"),
      span(() => `${mesh.val.nodes.length} nudos / ${mesh.val.elements.length} elem`),
    ),
    div(
      { class: "sd-row" },
      label("Masa por nudo [kg]:"),
      input({
        type: "number",
        step: "500",
        min: "500",
        value: () => String(floorMassKg.val),
        oninput: (e: Event) =>
          (floorMassKg.val = Math.max(500, Number((e.target as HTMLInputElement).value) || 5000)),
      }),
    ),
  ),
  div(
    { class: "sd-card" },
    h3("Excitación Sísmica y Amortiguamiento"),
    div(
      { class: "sd-row" },
      label("Registro:"),
      select(
        {
          onchange: (e: Event) => (signalPreset.val = (e.target as HTMLSelectElement).value),
        },
        option({ value: "el-centro" }, "El Centro 1940 NS"),
        option({ value: "ricker-pulse" }, "Pulso Cercano a Falla"),
        option({ value: "harmonic" }, "Armónico Resonante"),
      ),
    ),
    div(
      { class: "sd-row" },
      label("Amortiguamiento ζ:"),
      input({
        type: "number",
        step: "0.01",
        min: "0.0",
        max: "0.25",
        value: () => String(dampingRatio.val),
        oninput: (e: Event) =>
          (dampingRatio.val = Math.max(0, Number((e.target as HTMLInputElement).value) || 0)),
      }),
    ),
    div(
      { class: "sd-row" },
      label("Escala Deformada:"),
      input({
        type: "number",
        step: "5",
        min: "1",
        max: "200",
        value: () => String(deformationScale.val),
        oninput: (e: Event) =>
          (deformationScale.val = Math.max(1, Number((e.target as HTMLInputElement).value) || 20)),
      }),
    ),
  ),
  div(
    { class: "sd-card" },
    h3("Motor de Cálculo Híbrido"),
    div(
      { class: "sd-row" },
      label("Ejecución:"),
      select(
        {
          onchange: (e: Event) =>
            (solverMode.val = (e.target as HTMLSelectElement).value as "wasm-local" | "fastapi-python"),
        },
        option({ value: "wasm-local" }, "WASM + Newmark-β (Local)"),
        option({ value: "fastapi-python" }, "FastAPI Python (Híbrido)"),
      ),
    ),
    div(
      { class: "sd-row" },
      label("Max |ux| cubierta:"),
      span(() => {
        const maxU = Math.max(...topUxM.val.map((u) => Math.abs(u)), 0) * 1000;
        return `${maxU.toFixed(1)} mm`;
      }),
    ),
    div(
      { class: "sd-row" },
      label("Max |Vb| basal:"),
      span(() => {
        const maxV = Math.max(...baseShearKN.val.map((v) => Math.abs(v)), 0);
        return `${maxV.toFixed(1)} kN`;
      }),
    ),
  ),
);

const rightbar = div(
  { class: "sd-rightbar" },
  getGraphs({
    times,
    groundAcc,
    topUxM,
    baseShearKN,
    currentFrame,
  }),
);

document.body.appendChild(
  div(
    { class: "sd-layout" },
    sidebar,
    getViewer3D({
      mesh,
      components,
      currentPositions,
      lineUtilization,
      deformationScale,
    }),
    rightbar,
    getPlaybackBar({
      currentFrame,
      isPlaying,
      times,
      activeEngine,
      fundamentalPeriodS,
    }),
  ),
);
