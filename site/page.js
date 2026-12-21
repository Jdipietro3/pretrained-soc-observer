// Draws the page's diagrams and charts from results.js, which site/make_site_data.py writes.

const $ = (id) => document.getElementById(id);
const signed = (v, n = 0) => `${v < 0 ? "−" : v > 0 ? "+" : ""}${Math.abs(v).toFixed(n)}`;

// ---------------------------------------------------------------- drawing

const line = (x1, y1, x2, y2, cls) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${cls}"/>`;
const text = (x, y, s, anchor = "start", cls = "") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${s}</text>`;
const join = (points) => points.map((p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join("L");
const path = (points, color, width, dash = "") =>
  `<path d="M${join(points)}" fill="none" stroke="var(${color})" stroke-width="${width}" stroke-linejoin="round" ${dash && `stroke-dasharray="${dash}"`}/>`;

function marker(kind, x, y, color, r = 4.5) {
  const shape = {
    circle: `<circle cx="${x}" cy="${y}" r="${r}"`,
    square: `<rect x="${x - r}" y="${y - r}" width="${2 * r}" height="${2 * r}"`,
    up: `<path d="M${x} ${y - r - 1}l${r + 1} ${2 * r}h${-2 * (r + 1)}z"`,
    down: `<path d="M${x} ${y + r + 1}l${r + 1} ${-2 * r}h${-2 * (r + 1)}z"`,
  }[kind];
  return `${shape} fill="var(${color})" stroke="var(--bg)" stroke-width="1.5"/>`;
}

// y-axis name, turned to read upwards and centred on the axis
const yName = (s, top, bottom) => `<text transform="translate(12 ${(top + bottom) / 2}) rotate(-90)" text-anchor="middle">${s}</text>`;

// an SVG of the element's own width, so text stays the same size on every screen
function draw(el, height, body) {
  const width = Math.max(el.clientWidth, 200);
  el.innerHTML = `<svg viewBox="0 0 ${width} ${height}" height="${height}">${body(width)}</svg>`;
}

const tip = $("tip");
function showTip(e, html) {
  tip.innerHTML = html;
  tip.hidden = false;
  const x = e.clientX + 14, w = tip.offsetWidth;
  tip.style.left = `${x + w > innerWidth - 8 ? e.clientX - w - 14 : x}px`;
  tip.style.top = `${Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8)}px`;
}
const hideTip = () => (tip.hidden = true);

// charge in % every 10 s: the truth in black, one estimate, and optionally the gap between them shaded
function traceChart(el, height, { minutes, soc, est, color, dash, gap }) {
  draw(el, height, (w) => {
    const L = 58, R = 4, T = 8, B = 42;
    const x = (m) => L + (m / minutes) * (w - L - R), y = (s) => T + (1 - Math.min(Math.max(s, 0), 100) / 105) * (height - T - B);
    const step = [10, 20, 30, 60].find((s) => minutes / s <= 6);
    let out = yName("State of charge (%)", T, height - B);
    for (const s of [0, 25, 50, 75, 100]) out += line(L, y(s), w - R, y(s), "grid") + text(L - 8, y(s) + 4, s, "end");
    for (let m = 0; m <= minutes; m += step) out += text(x(m), height - B + 18, m, "middle");
    out += text((L + w - R) / 2, height - 4, "Time (minutes)", "middle");
    const points = (v) => v.map((s, k) => [x(Math.min(k / 6, minutes)), y(s)]);
    const a = points(soc), b = points(est);
    if (gap) out += `<path d="M${join(a.slice(0, b.length))}L${join(b.toReversed())}Z" fill="var(${color})" opacity="0.22"/>`;
    return out + path(b, color, 2, dash) + path(a, "--ink", 3);
  });
}

// ---------------------------------------------------------------- one step of the observer

const ARROW = `<defs><marker id="head" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0.5L8 4L0 7.5z" fill="var(--ink)"/></marker></defs>`;
const arrow = (d, dash = "") => `<path d="${d}" fill="none" stroke="var(--ink)" stroke-width="1.5" marker-end="url(#head)" ${dash && `stroke-dasharray="${dash}"`}/>`;

function box(x, y, w, h, title, lines, learned) {
  const cx = x + w / 2, top = y + h / 2 - (lines.length * 17) / 2 + 5;
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" fill="var(${learned ? "--ink" : "--bg"})" stroke="var(--ink)" stroke-width="1.5"/>`
    + text(cx, top, title, "middle", learned ? "title on" : "title")
    + lines.map((s, i) => text(cx, top + 18 + i * 17, s, "middle", learned ? "on" : "")).join("");
}

const plus = (x, y) => `<path d="M${x - 13} ${y}a13 13 0 1 0 26 0a13 13 0 1 0 -26 0M${x - 6} ${y}h12M${x} ${y - 6}v12" fill="none" stroke="var(--ink)" stroke-width="1.5"/>`;

function observerWide(w) {
  const h = 78, y1 = 48, y2 = 206, m1 = y1 + h / 2, m2 = y2 + h / 2, between = (y1 + h + y2) / 2 + 4;
  const a = { x: 1, w: w * 0.18 }, c = { x: w * 0.275, w: w * 0.225 }, n = { x: w * 0.585, w: w * 0.17 }, o = { x: w * 0.84, w: w * 0.16 - 1 };
  const mid = (b) => b.x + b.w / 2, end = (b) => b.x + b.w, bend = end(a) + (c.x - end(a)) * 0.35;
  return ARROW
    + box(a.x, y1, a.w, h, "Last estimate", ["from 10 seconds ago"])
    + box(a.x, y2, a.w, h, "Sensor readings", ["voltage, current,", "temperature"])
    + box(c.x, y1, c.w, h, "Count the charge", ["last estimate minus", "what flowed out"])
    + box(c.x, y2, c.w, h, "Compare the voltage", ["measured, minus resting", "voltage at that charge"])
    + box(n.x, y2, n.w, h, "Network", ["how wrong is", "the estimate?"], true)
    + box(o.x, y1, o.w, h, "New estimate", ["state of charge"])
    + plus(mid(n), m1)
    + arrow(`M${end(a)} ${m1 - 14}H${c.x - 2}`)
    + arrow(`M${end(a)} ${m2 - 18}H${bend}V${m1 + 18}H${c.x - 2}`) + text(bend + 8, between, "current")
    + arrow(`M${end(a)} ${m2 + 10}H${c.x - 2}`) + text((end(a) + c.x) / 2, m2 + 28, "voltage", "middle")
    + arrow(`M${mid(c)} ${y1 + h}V${y2 - 2}`) + text(mid(c) + 10, between, "estimate so far")
    + arrow(`M${end(c)} ${m2}H${n.x - 2}`) + text((end(c) + n.x) / 2, m2 - 9, "gap", "middle")
    + arrow(`M${mid(a)} ${y2 + h}V${y2 + h + 26}H${mid(n)}V${y2 + h + 2}`) + text(mid(c), y2 + h + 20, "all readings from the last 10 seconds", "middle")
    + arrow(`M${end(c)} ${m1}H${mid(n) - 15}`)
    + arrow(`M${mid(n)} ${y2}V${m1 + 15}`) + text(mid(n) + 12, between - 8, "correction,") + text(mid(n) + 12, between + 9, "at most 2 points")
    + arrow(`M${mid(n) + 13} ${m1}H${o.x - 2}`)
    + arrow(`M${mid(o)} ${y1}V14H${mid(a)}V${y1 - 2}`, "5 4") + text(w / 2, 32, "10 seconds later, the new estimate becomes the last estimate", "middle");
}

function observerNarrow(w) {
  const h = 84, bw = (w - 16 - 12 - 24) / 2, x1 = 16, x2 = x1 + bw + 24, Y = [2, 130, 258, 370], c1 = x1 + bw / 2, c2 = x2 + bw / 2;
  return ARROW
    + box(x1, Y[0], bw, h, "Last estimate", ["from 10 s ago"])
    + box(x2, Y[0], bw, h, "Sensors", ["voltage, current,", "temperature"])
    + box(x1, Y[1], bw, h, "Count the charge", ["last estimate minus", "what flowed out"])
    + box(x2, Y[1], bw, h, "Compare voltage", ["measured, minus", "resting voltage", "at that charge"])
    + box(x2, Y[2], bw, h, "Network", ["correction of", "at most 2 points"], true)
    + box(x1, Y[3], bw, h, "New estimate", ["state of charge"])
    + plus(c1, Y[2] + h / 2)
    + arrow(`M${c1 - 24} ${Y[0] + h}V${Y[1] - 2}`)
    + arrow(`M${x2 + 14} ${Y[0] + h}V${Y[0] + h + 24}H${c1 + 24}V${Y[1] - 2}`) + text(x2 + 6, Y[0] + h + 17, "current", "end")
    + arrow(`M${c2} ${Y[0] + h}V${Y[1] - 2}`) + text(c2 + 8, Y[0] + h + 27, "voltage")
    + arrow(`M${x1 + bw} ${Y[1] + h / 2}H${x2 - 2}`)
    + arrow(`M${c2} ${Y[1] + h}V${Y[2] - 2}`) + text(c2 + 8, Y[1] + h + 27, "gap")
    + arrow(`M${x2 + bw} ${Y[0] + h / 2}H${w - 1}V${Y[2] + h / 2}H${x2 + bw + 2}`)
    + arrow(`M${c1} ${Y[1] + h}V${Y[2] + h / 2 - 15}`)
    + arrow(`M${x2} ${Y[2] + h / 2}H${c1 + 15}`)
    + arrow(`M${c1} ${Y[2] + h / 2 + 13}V${Y[3] - 2}`)
    + arrow(`M${x1} ${Y[3] + h / 2}H3V${Y[0] + h / 2}H${x1 - 2}`, "5 4")
    + ["10 seconds later,", "this becomes the", "last estimate."].map((s, i) => text(x2, Y[3] + 30 + i * 17, s)).join("");
}

function drawObserver() {
  const wide = $("observer").clientWidth >= 860;
  draw($("observer"), wide ? 314 : 456, wide ? observerWide : observerNarrow);
}

function drawWhy() {
  const { why } = RESULTS;
  for (const [id, key] of [["p-count", "count"], ["p-volt", "voltage"]]) traceChart($(id), 220, { ...why, est: why[key], color: "--cc" });
}

// ---------------------------------------------------------------- pretrain, fine-tune, test

function spark(v, x, y, w, h, n, width) {
  const at = (u, k) => [x + (k / (n - 1)) * w, y + (1 - (Math.min(Math.max(u, 2.7), 4.2) - 2.7) / 1.5) * h];
  return path(v.map(at), "--ink", width);
}

function drawStages() {
  const cols = 8, rows = 5, n = Math.max(...RESULTS.sim.map((r) => r.v.length));
  const cells = Array.from({ length: cols * rows }, (_, i) => RESULTS.sim[Math.floor((i * RESULTS.sim.length) / (cols * rows))]);
  draw($("wall"), 150, (w) => {
    const L = 22, cw = (w - L) / cols;
    return yName("Voltage", 0, 120) + text((L + w) / 2, 146, "Time (up to 1 hour each)", "middle")
      + cells.map((r, i) => spark(r.v, L + (i % cols) * cw + 2, Math.floor(i / cols) * 24, cw - 6, 22, n, 1)).join("");
  });
  for (const id of ["real-a", "real-b"]) draw($(id), 150, (w) => {
    const L = 40, T = 4, H = 106, hours = RESULTS.real.length / 120, y = (v) => T + (1 - (v - 2.7) / 1.5) * H;
    return yName("Voltage (V)", T, T + H) + [3, 3.5, 4].map((v) => line(L, y(v), w, y(v), "grid") + text(L - 6, y(v) + 4, v, "end")).join("")
      + [0, 1, 2].map((h) => text(L + (h / hours) * (w - L - 4), 128, h, "middle")).join("") + text((L + w) / 2, 146, "Time (hours)", "middle")
      + spark(RESULTS.real, L, T, w - L - 4, H, RESULTS.real.length, 1.75);
  });

  draw($("circuit"), 150, (w) => {
    const W = Math.min(w, 280), x0 = (w - W) / 2, y = 44, x = (f) => x0 + f * W;
    const wire = (d) => `<path d="${d}" fill="none" stroke="var(--ink)" stroke-width="1.75"/>`;
    const resistor = (cx, cy) => `<rect x="${cx - 19}" y="${cy - 7}" width="38" height="14" fill="var(--shade)" stroke="var(--ink)" stroke-width="1.75"/>`;
    return wire(`M${x(0.06)} 126V${y}H${x(0.56)}M${x(0.9)} ${y}H${x(1)}M${x(0.06)} 126H${x(1)}`)
      + wire(`M${x(0.56)} 24V66M${x(0.9)} 24V66M${x(0.56)} 24H${x(0.9)}M${x(0.56)} 66H${x(0.73) - 4}M${x(0.73) + 4} 66H${x(0.9)}M${x(0.73) - 4} 56V76M${x(0.73) + 4} 56V76`)
      + `<circle cx="${x(0.06)}" cy="86" r="14" fill="var(--shade)" stroke="var(--ink)" stroke-width="1.75"/>` + text(x(0.06), 91, "V", "middle", "name")
      + resistor(x(0.32), y) + resistor(x(0.73), 24);
  });

  const { soc, minutes } = RESULTS.examples[0];
  draw($("starts"), 230, (w) => {
    const L = 50, y = (s) => 8 + (1 - s / 105) * 178, x = (k) => L + (k / (soc.length - 1)) * (w - L - 4);
    const axes = yName("State of charge (%)", 8, 186) + text((L + w) / 2, 226, "Time (minutes)", "middle")
      + [0, 50, 100].map((s) => line(L, y(s), w, y(s), "grid") + text(L - 10, y(s) + 4, s, "end")).join("")
      + [0, 20, 40, 60].map((m) => text(L + (m / minutes) * (w - L - 4), 206, m, "middle")).join("");
    const start = [["20 high", 100, 5], ["correct", soc[0], -7], ["20 low", 60, 18]];
    return axes + path(soc.map((s, k) => [x(k), y(s)]), "--ink", 2.5)
      + start.map(([name, s, dy]) => marker("circle", L, y(s), "--ink", 5) + text(L + 13, y(s) + dy, name, "start", "name")).join("")
      + text(x(soc.length * 0.5) + 6, y(soc[Math.floor(soc.length * 0.5)]) - 6, "true charge", "start", "name");
  });
}

// ---------------------------------------------------------------- one test drive

const TRIO = [
  { key: "finetuned", name: "Fine-tuned network", how: "Pretrained in simulation, then one real drive", color: "--small" },
  { key: "ekf", name: "Calibrated Kalman filter", how: "Circuit fitted to one real drive", color: "--ekf", dash: "6 4" },
  { key: "scratch", name: "Network without pretraining", how: "Trained on one real drive only", color: "--scratch" },
];
const EXAMPLE_NOTE = {
  "0degC_HWFET": "All three correct most of the 20-point starting error within the first few minutes. After that, the fine-tuned network stays closest to the true charge.",
  "0degC_UDDS": "The calibrated filter clearly wins this one. No method wins every drive, so the averages in the next section count for more than any single drive.",
  "n20degC_US06": "The hardest of the 16 drives. The cell is very cold and the driving is aggressive, and the one real drive each method learned from was at 10 °C.",
};
let example = "0degC_HWFET";

function drawExample() {
  const d = RESULTS.examples.find((e) => e.name === example);
  $("trio").innerHTML = TRIO.map((m) => `<figure><h3>${m.name}</h3><p class="how">${m.how}</p><b>${d.rmse[m.key].toFixed(1)}% error</b><div class="chart" id="t-${m.key}" role="img" aria-label="${m.name}, ${d.rmse[m.key].toFixed(1)}% error"></div></figure>`).join("");
  for (const m of TRIO) traceChart($(`t-${m.key}`), 250, { ...d, est: d.est[m.key], color: m.color, dash: m.dash, gap: true });
  $("ex-note").textContent = EXAMPLE_NOTE[example];
}
document.querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", () => {
  example = b.dataset.example;
  document.querySelectorAll("[data-example]").forEach((o) => o.setAttribute("aria-pressed", o === b));
  drawExample();
}));

// ---------------------------------------------------------------- learning curves

const LINES = [
  { key: "pretrained", name: "Fine-tuned, 835k", color: "--big", mark: "circle" },
  { key: "gru_head", name: "Fine-tuned, 19k", color: "--small", mark: "square" },
  { key: "scratch", name: "No pretraining, 835k", color: "--scratch", mark: "up" },
  { key: "ekf", name: "Calibrated Kalman filter", color: "--ekf", dash: "6 4", mark: "down" },
];
const BUDGETS = [0, 1, 2, 4, 8];
const swatch = (m) => `<svg viewBox="0 0 22 18" aria-hidden="true"><line x1="0" y1="9" x2="22" y2="9" stroke="var(${m.color})" stroke-width="2.5" ${m.dash ? `stroke-dasharray="${m.dash}"` : ""}/>${marker(m.mark, 11, 9, m.color, 4)}</svg>`;
const drivesUsed = (n) => (n === 0 ? "Pretrained only" : `${n} real drive${n > 1 ? "s" : ""}`);

function curvePoint(cell, key, n) {
  const at = (m) => RESULTS.curve.find((r) => r.cell === cell && r.method === m && r.n_files === n);
  if (key !== "ekf") return at(key);
  return [at("ekf_tsched"), at("ekf_2rc")].filter(Boolean).sort((a, b) => a.mean - b.mean)[0];
}

function drawCurves() {
  $("curve-legend").innerHTML = LINES.map((m) => `<li>${swatch(m)}<span>${m.name}</span></li>`).join("");
  for (const cell of ["HG2", "Panasonic"]) {
    const el = $(`c-${cell}`), H = 330;
    draw(el, H, (w) => {
      const L = 54, R = 4, T = 8, B = 58, slot = (w - L - R) / 5;
      const x = (n) => L + slot * (BUDGETS.indexOf(n) + 0.5), y = (v) => T + (1 - Math.log(v) / Math.log(20)) * (H - T - B);
      let out = yName("Error (%, log scale)", T, H - B) + `<rect x="${L}" y="${T}" width="${slot}" height="${H - T - B}" fill="var(--shade)"/>`;
      out += [1, 2, 5, 10, 20].map((v) => line(L, y(v), w - R, y(v), "grid") + text(L - 8, y(v) + 4, v, "end")).join("");
      out += BUDGETS.map((n) => text(x(n), H - B + 18, n, "middle")).join("");
      out += text(x(0), H - B + 36, "pretrained", "middle") + text(x(0), H - B + 51, "only", "middle") + text((x(1) + x(8)) / 2, H - B + 40, "Real drives used", "middle");
      LINES.toReversed().forEach((m, k) => {
        const dx = (k - 1.5) * 5, pts = BUDGETS.map((n) => ({ n, ...curvePoint(cell, m.key, n) })).filter((p) => p.mean);
        out += path(pts.map((p) => [x(p.n) + dx, y(p.mean)]), m.color, 2, m.dash);
        out += pts.map((p) => `<line x1="${x(p.n) + dx}" x2="${x(p.n) + dx}" y1="${y(p.lo)}" y2="${y(p.hi)}" stroke="var(${m.color})" stroke-width="1.5"/>` + marker(m.mark, x(p.n) + dx, y(p.mean), m.color)).join("");
      });
      return out + BUDGETS.map((n) => `<rect data-n="${n}" x="${x(n) - slot / 2}" y="0" width="${slot}" height="${H - B}" fill="transparent"/>`).join("");
    });
    el.querySelectorAll("[data-n]").forEach((r) => {
      const n = +r.dataset.n, shown = LINES.filter((m) => curvePoint(cell, m.key, n));
      r.addEventListener("pointermove", (e) => showTip(e, `<strong>${drivesUsed(n)}</strong>` + shown.map((m) => `${n ? m.name : m.name.replace("Fine-tuned", "Pretrained")}: ${curvePoint(cell, m.key, n).mean.toFixed(2)}%`).join("<br>")));
      r.addEventListener("pointerleave", hideTip);
    });
  }
  const rows = [...LINES, { key: "fnn", name: "Published feedforward network" }], cells = [["HG2", "LG"], ["Panasonic", "Panasonic"]];
  const lowest = (cell, n) => Math.min(...rows.map((m) => curvePoint(cell, m.key, n)?.mean ?? Infinity));
  const value = (cell, key, n) => {
    const p = curvePoint(cell, key, n);
    return p ? `<td>${p.mean === lowest(cell, n) ? `<b>${p.mean.toFixed(2)}%</b>` : `${p.mean.toFixed(2)}%`}</td>` : "<td></td>";
  };
  $("curve-table").innerHTML = `<table><thead><tr><th>Error after 20 minutes, by real drives used</th>${cells.flatMap(([, c]) => BUDGETS.map((n) => `<th>${c}, ${n}</th>`)).join("")}</tr></thead><tbody>`
    + rows.map((m) => `<tr><th>${m.name}</th>${cells.flatMap(([c]) => BUDGETS.map((n) => value(c, m.key, n))).join("")}</tr>`).join("") + "</tbody></table>";
}

// ---------------------------------------------------------------- against the calibrated filter

function drawVerdict() {
  const rows = [["835k", "HG2", "LG"], ["835k", "Panasonic", "Panasonic"], ["19k", "HG2", "LG"], ["19k", "Panasonic", "Panasonic"]];
  const cell = ([mean, lo, hi], failed) => {
    const range = `<small>${signed(lo, 2)} to ${signed(hi, 2)}</small>`;
    if (lo <= 0 && hi >= 0) return `<td>Tie${range}</td>`;
    return `<td class="win">${mean < 0 ? "Network" : "Filter"} by ${Math.abs(mean).toFixed(1)}${failed ? "*" : ""}${range}</td>`;
  };
  $("verdict").innerHTML = `<thead><tr><th>Fine-tuned network, cell</th>${BUDGETS.slice(1).map((n) => `<th>${drivesUsed(n)}</th>`).join("")}</tr></thead><tbody>`
    + rows.map(([size, key, name]) => `<tr><th>${size}, ${name}</th>${RESULTS.vs_ekf[key][size].map((v, i) => cell(v, key === "HG2" && i === 0)).join("")}</tr>`).join("") + "</tbody>";
}

// ---------------------------------------------------------------- page controls

const root = document.documentElement;
const isDark = () => (root.dataset.theme ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
const nameTheme = () => ($("theme").textContent = isDark() ? "Light mode" : "Dark mode");
$("theme").addEventListener("click", () => {
  root.dataset.theme = isDark() ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch (e) {}
  nameTheme();
});
nameTheme();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", nameTheme);

$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("bibtex").textContent); $("copy").textContent = "Copied"; }
  catch (e) { getSelection().selectAllChildren($("bibtex")); $("copy").textContent = "Selected"; }
  setTimeout(() => ($("copy").textContent = "Copy"), 1500);
});

function drawAll() { drawObserver(); drawWhy(); drawStages(); drawExample(); drawCurves(); }
drawAll();
drawVerdict();
let resizeTimer, lastWidth = innerWidth;
addEventListener("resize", () => {
  if (innerWidth === lastWidth) return;
  lastWidth = innerWidth;
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(drawAll, 120);
});
