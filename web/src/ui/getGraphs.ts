import van, { type State } from "vanjs-core";

function drawSeries(
  canvas: HTMLCanvasElement,
  times: number[],
  values: number[],
  currentTime: number,
  yUnit: string,
  strokeColor: string,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 330;
  const h = canvas.clientHeight || 132;
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  if (times.length < 2 || values.length < 2) {
    ctx.restore();
    return;
  }

  const pad = { left: 46, right: 12, top: 10, bottom: 22 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const minT = times[0];
  const maxT = times[times.length - 1] || 1;
  const maxAbs = Math.max(...values.map((v) => Math.abs(v)), 1e-6) * 1.12;
  const minY = -maxAbs;
  const maxY = maxAbs;

  const toX = (t: number) => pad.left + ((t - minT) / (maxT - minT)) * pw;
  const toY = (v: number) => pad.top + ph - ((v - minY) / (maxY - minY)) * ph;

  // Zero reference line
  const y0 = toY(0);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(pad.left, y0);
  ctx.lineTo(pad.left + pw, y0);
  ctx.stroke();
  ctx.setLineDash([]);

  // Labels
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px Inter, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText(maxAbs.toFixed(2), pad.left - 5, pad.top + 8);
  ctx.fillText("0.00", pad.left - 5, y0 + 3);
  ctx.fillText((-maxAbs).toFixed(2), pad.left - 5, pad.top + ph);
  ctx.textAlign = "left";
  ctx.fillText(yUnit, 4, 12);

  // Curve
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let i = 0; i < times.length; i++) {
    const x = toX(times[i]);
    const y = toY(values[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Time cursor
  const cx = toX(currentTime);
  ctx.strokeStyle = "#f43f5e";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx, pad.top);
  ctx.lineTo(cx, pad.top + ph);
  ctx.stroke();

  ctx.restore();
}

export function getGraphs({
  times,
  groundAcc,
  topUxM,
  baseShearKN,
  currentFrame,
}: {
  times: State<number[]>;
  groundAcc: State<number[]>;
  topUxM: State<number[]>;
  baseShearKN: State<number[]>;
  currentFrame: State<number>;
}): HTMLElement {
  const wrap = document.createElement("div");
  wrap.style.display = "flex";
  wrap.style.flexDirection = "column";
  wrap.style.gap = "10px";

  const cAcc = document.createElement("canvas");
  cAcc.className = "sd-graph";
  const cDisp = document.createElement("canvas");
  cDisp.className = "sd-graph";
  const cShear = document.createElement("canvas");
  cShear.className = "sd-graph";

  const makeBlock = (title: string, canvas: HTMLCanvasElement) => {
    const card = document.createElement("div");
    card.className = "sd-card";
    const h = document.createElement("h3");
    h.textContent = title;
    card.append(h, canvas);
    return card;
  };

  wrap.append(
    makeBlock("Aceleración del Suelo ag(t) [m/s²]", cAcc),
    makeBlock("Desplazamiento en Cubierta ux(t) [mm]", cDisp),
    makeBlock("Cortante Basal Vb(t) [kN]", cShear),
  );

  van.derive(() => {
    const t = times.val;
    const idx = currentFrame.val;
    const curT = t[idx] ?? 0;
    const uxMm = topUxM.val.map((u) => u * 1000);
    drawSeries(cAcc, t, groundAcc.val, curT, "m/s²", "#38bdf8");
    drawSeries(cDisp, t, uxMm, curT, "mm", "#10b981");
    drawSeries(cShear, t, baseShearKN.val, curT, "kN", "#f59e0b");
  });

  return wrap;
}
