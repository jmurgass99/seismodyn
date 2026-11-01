import van, { type State } from "vanjs-core";

const { button, div, input, span } = van.tags;

export function getPlaybackBar({
  currentFrame,
  isPlaying,
  times,
  activeEngine,
  fundamentalPeriodS,
}: {
  currentFrame: State<number>;
  isPlaying: State<boolean>;
  times: State<number[]>;
  activeEngine: State<string>;
  fundamentalPeriodS: State<number>;
}): HTMLElement {
  return div(
    { class: "sd-footer" },
    button(
      {
        class: "sd-btn",
        onclick: () => {
          if (!isPlaying.val && currentFrame.val >= times.val.length - 1) {
            currentFrame.val = 0;
          }
          isPlaying.val = !isPlaying.val;
        },
      },
      () => (isPlaying.val ? "⏸ Pausar" : "▶ Reproducir Sismo"),
    ),
    input({
      type: "range",
      style: "flex: 1; accent-color: #38bdf8;",
      min: "0",
      max: () => String(Math.max(0, times.val.length - 1)),
      value: () => String(currentFrame.val),
      oninput: (e: Event) => {
        isPlaying.val = false;
        currentFrame.val = Number((e.target as HTMLInputElement).value);
      },
    }),
    span(
      { style: "font-variant-numeric: tabular-nums; font-size: 0.85rem; min-width: 115px;" },
      () => {
        const t = times.val[currentFrame.val] ?? 0;
        const tEnd = times.val[times.val.length - 1] ?? 0;
        return `t = ${t.toFixed(2)} / ${tEnd.toFixed(2)} s`;
      },
    ),
    span(
      { class: "sd-badge" },
      () => `T₁ = ${fundamentalPeriodS.val.toFixed(3)} s`,
    ),
    span(
      { class: "sd-badge" },
      () => (activeEngine.val === "fastapi-python" ? "⚡ FastAPI Python" : "⚙️ WASM + Newmark-β"),
    ),
  );
}
