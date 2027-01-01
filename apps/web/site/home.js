"use strict";
const HL_KEYWORDS = /\b(const|let|var|function|return|for|while|if|else|import|from|export|async|await|new|of|class|as|void|kernel|device|constant|using|namespace|fn|use|mut|match|Ok|Some|None|self|true|false)\b/;
function highlight(src) {
  const re = /(\/\/@tachyon[^\n]*)|(\/\/[^\n]*)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`[^`]*`)|\b(\d+(?:\.\d+)?)\b|\b([A-Za-z_][\w]*)(?=\s*\()|\b([A-Za-z_]\w*)\b/g;
  let out = "", last = 0, m;
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  while ((m = re.exec(src))) {
    out += esc(src.slice(last, m.index));
    if (m[1]) out += '<span class="d">' + esc(m[1]) + "</span>";
    else if (m[2]) out += '<span class="c">' + esc(m[2]) + "</span>";
    else if (m[3]) out += '<span class="s">' + esc(m[3]) + "</span>";
    else if (m[4]) out += '<span class="n">' + m[4] + "</span>";
    else if (m[5]) out += HL_KEYWORDS.test(m[5]) && m[5].length === m[5].match(HL_KEYWORDS)[0].length ? '<span class="k">' + m[5] + "</span>" : '<span class="f">' + m[5] + "</span>";
    else out += HL_KEYWORDS.test(m[6]) && m[6] === m[6].match(HL_KEYWORDS)[0] ? '<span class="k">' + m[6] + "</span>" : m[6];
    last = re.lastIndex;
  }
  return out + esc(src.slice(last));
}

// Theme toggle (light default matching original tachyon site.css)
const themeBtn = document.getElementById("theme-toggle");
if (themeBtn) themeBtn.addEventListener("click", () => {
  const dark = document.documentElement.getAttribute("data-theme") === "dark";
  document.documentElement.setAttribute("data-theme", dark ? "light" : "dark");
  themeBtn.textContent = dark ? "Dark" : "Light";
});

// Hero command tabs
const CMDS = {
  xmas: "xmas build src/server.ts -o dist/server  # 24 MB · 26.8 ms · zero linker",
  tachyonc: "tachyonc app.ts -o app  # 3.7 MB native binary · NJVM AOT",
  gpu: "tachyonc kernel.ts --emit-metal out.metal --emit-spirv out.spv",
  hmr: "xmas run --hmr src/app.ts  # instant export-slot hot swap"
};
const cmdText = document.getElementById("cmd-text");
let activeCmd = CMDS.xmas;
document.querySelectorAll(".cmdtabs button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".cmdtabs button").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
    activeCmd = CMDS[btn.dataset.cmd];
    cmdText.textContent = activeCmd;
  });
});
document.getElementById("cmd-copy").addEventListener("click", async (e) => {
  try { await navigator.clipboard.writeText(activeCmd.split("  #")[0]); } catch {}
  e.target.textContent = "Copied";
  setTimeout(() => { e.target.textContent = "Copy"; }, 1400);
});

// Original Mandelbrot console (real Tachyon wasm32 worker)
const SOURCE_FILES = { js: "mandelbrot.js", host: "worker.js", paint: "paint.js" };
const SOURCES = {};
const panel = document.querySelector("[data-panel]");
const canvas = panel.querySelector("canvas");
const source = panel.querySelector(".source");
const code = source.querySelector(".code");
const picker = source.querySelector("select");

async function showSource(which) {
  if (!(which in SOURCES)) SOURCES[which] = await (await fetch(SOURCE_FILES[which])).text();
  code.innerHTML = highlight(SOURCES[which]);
  code.scrollTop = 0;
}
picker.addEventListener("change", () => showSource(picker.value));
showSource("js");

panel.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  panel.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
  const demo = tab.dataset.view === "demo";
  canvas.hidden = !demo; source.hidden = demo;
  panel.querySelectorAll("[data-demo-only]").forEach((el) => { el.style.visibility = demo ? "" : "hidden"; });
}));
source.querySelector("[data-copy]").addEventListener("click", async (e) => {
  try { await navigator.clipboard.writeText(SOURCES[picker.value]); e.target.textContent = "Copied"; }
  catch {}
  setTimeout(() => { e.target.textContent = "Copy"; }, 1400);
});
panel.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
  panel.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
}));

const ctx = canvas.getContext("2d");
const stats = {
  progress: panel.querySelector("[data-progress]"),
  time: panel.querySelector("[data-time]"),
  iters: panel.querySelector("[data-iters]"),
  state: panel.querySelector(".state"),
};
const VIEW = { cx: -0.75, cy: 0, span: 3.3 };
const LEVELS = {
  Low: { width: 480, height: 360, maxIter: 200 },
  Mid: { width: 640, height: 480, maxIter: 300 },
  High: { width: 960, height: 720, maxIter: 500 },
};
const meta = (k) => panel.querySelector('[data-meta="' + k + '"]');
let level = "Mid", jobId = 0, job = null, frame = null;

function setState(text, done) {
  stats.state.classList.toggle("done", !!done);
  stats.state.lastChild.textContent = text;
}
function show(progress, ms, iters) {
  stats.progress.textContent = Math.round(progress * 100) + "%";
  stats.time.textContent = (ms / 1000).toFixed(2) + " s";
  stats.iters.textContent = iters.toLocaleString("en-US");
}

const worker = new Worker("worker.js");
setState("Loading engine");
function run() {
  job = Object.assign({ id: ++jobId }, VIEW, LEVELS[level]);
  canvas.width = job.width; canvas.height = job.height;
  ctx.fillStyle = "#111111"; ctx.fillRect(0, 0, job.width, job.height);
  frame = ctx.getImageData(0, 0, job.width, job.height);
  show(0, 0, 0);
  meta("size").textContent = job.width + " × " + job.height + ", " + job.maxIter + " max iterations";
  if (worker.ready) setState("Computing");
  worker.postMessage(job);
}
worker.onmessage = ({ data }) => {
  if (data.type === "ready") {
    worker.ready = true;
    meta("engine").textContent = "Tachyon " + data.version + " · wasm32";
    meta("commit").textContent = data.commit;
    meta("load").textContent = Math.round(data.loadMs) + " ms";
    setState("Computing");
    return;
  }
  if (data.type === "error") { setState("Error"); console.error(data.message); return; }
  if (data.id !== jobId) return;
  if (data.type === "band") {
    paint(frame, data);
    ctx.putImageData(frame, 0, 0, 0, data.y0, job.width, data.rows);
    show(data.progress, data.engineMs, data.iterations);
  } else if (data.type === "done") setState("Done", true);
};
panel.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
  level = b.textContent;
  run();
}));
panel.querySelector("[data-run]").addEventListener("click", run);
run();

// Showdown interactive bar chart
const SHOWDOWN_CHARTS = {
  compute: {
    unit: "ms · Lower is faster · Linux x86_64",
    foot: "Same-source TypeScript intloop: Tachyon NJVM AOT is 4.00× faster than Node.js V8 and 4.67× faster than Bun 1.5.",
    rows: [
      { name: "Tachyon / Xmas.JS (NJVM AOT)", val: "125.9 ms", pct: 21, cls: "xmas", win: true },
      { name: "Node.js (V8)", val: "504.0 ms", pct: 86, cls: "node" },
      { name: "Bun 1.5", val: "588.1 ms", pct: 100, cls: "bun" },
      { name: "🪦 R.I.P Deno", val: "V8 bound", pct: 88, cls: "deno" },
    ],
  },
  size: {
    unit: "MB · Lower is smaller · Hono + Zod + SQLite",
    foot: "Linkerless xmas-stub + XMASPK3 companion VFS produces 24.1 MB binaries (engine-only tachyonc: 3.7 MB) vs 153.9 MB on Bun.",
    rows: [
      { name: "tachyonc (Engine-only stub)", val: "3.7 MB", pct: 3, cls: "xmas", win: true },
      { name: "xmas build (Full runtime)", val: "24.1 MB", pct: 16, cls: "xmas", win: true },
      { name: "🪦 R.I.P deno compile", val: "~95+ MB", pct: 62, cls: "deno" },
      { name: "bun build --compile", val: "153.9 MB", pct: 100, cls: "bun" },
    ],
  },
  compile: {
    unit: "ms · Lower is faster · Cold AOT build",
    foot: "Single-pass parallel tsrs frontend + DashMap resolver. Zero OXC, zero Rolldown, zero clang/ld.",
    rows: [
      { name: "xmas build (Cold)", val: "26.8 ms", pct: 12, cls: "xmas", win: true },
      { name: "bun build --compile", val: "225.3 ms", pct: 100, cls: "bun" },
      { name: "🪦 R.I.P deno compile", val: "Slow bundle", pct: 95, cls: "deno" },
    ],
  },
  generators: {
    unit: "ms · Lower is faster · Stackless coroutines",
    foot: "Unified NJVM stackless coroutine state machines: 3.45× faster than Node.js V8 and 1.46× faster than Bun 1.5.",
    rows: [
      { name: "Tachyon / Xmas.JS (NJVM AOT)", val: "19.7 ms", pct: 29, cls: "xmas", win: true },
      { name: "Bun 1.5", val: "28.8 ms", pct: 42, cls: "bun" },
      { name: "Node.js (V8)", val: "68.0 ms", pct: 100, cls: "node" },
      { name: "🪦 R.I.P Deno", val: "V8 bound", pct: 100, cls: "deno" },
    ],
  },
};
function renderChart(key) {
  const c = SHOWDOWN_CHARTS[key];
  document.getElementById("chart-unit").textContent = c.unit;
  document.getElementById("chart-foot").textContent = c.foot;
  document.getElementById("chart-rows").innerHTML = c.rows.map((r) =>
    '<div class="brow ' + (r.win ? "win" : "") + '">' +
      '<div class="brow-top"><span class="brow-name">' + r.name + '</span><span class="brow-val">' + r.val + '</span></div>' +
      '<div class="btrack"><div class="bfill ' + r.cls + '" style="width:' + r.pct + '%"></div></div>' +
    '</div>'
  ).join("");
}
document.querySelectorAll("#chart-tabs button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#chart-tabs button").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
    renderChart(btn.dataset.bench);
  });
});
renderChart("compute");

// GPU & FFI code tabs (highlighted with original monochrome + accent highlighter)
const GPU_SRC = {
  ts: [
    'import { gpu, Buffer, BufferMut, f32, u32 } from "tachyon:gpu";',
    '',
    '//@tachyon kernel workgroup(64, 1, 1)',
    'function saxpy(a: f32, x: Buffer<f32>, y: Buffer<f32>, out: BufferMut<f32>): void {',
    '  const i: u32 = gpu.globalId().x;',
    '  if (i >= out.length) return;',
    '  out.set(i, a * (x.get(i) ?? 0.0) + (y.get(i) ?? 0.0));',
    '}',
    '',
    '// Dispatch directly on Vulkan / Metal — zero external shader compiler',
    'saxpy.dispatch(Math.ceil(n / 64), 2.5, bufX, bufY, bufOut);',
  ].join("\n"),
  metal: [
    '// Emitted Metal MSL 3.x via NJVM (also emits SPIR-V 1.5)',
    '// $ tachyonc saxpy.ts --emit-metal out.metal --emit-spirv out.spv',
    '#include <metal_stdlib>',
    'using namespace metal;',
    '',
    'kernel void saxpy(',
    '  constant float& a [[buffer(0)]],',
    '  device const float* x [[buffer(1)]],',
    '  device const float* y [[buffer(2)]],',
    '  device float* out [[buffer(3)]],',
    '  constant uint& out_len [[buffer(4)]],',
    '  uint gid [[thread_position_in_grid]]',
    ') {',
    '  if (gid >= out_len) return;',
    '  out[gid] = a * x[gid] + y[gid];',
    '}',
  ].join("\n"),
  shared: [
    'import { gpu, sync, atomic, BufferMut, u32 } from "tachyon:gpu";',
    '',
    '//@tachyon shared align(16)',
    'const tile = gpu.shared<u32>(64);',
    '',
    '//@tachyon kernel workgroup(64, 1, 1)',
    'function histogram(input: BufferMut<u32>, bins: BufferMut<u32>): void {',
    '  const lid = gpu.localIdX();',
    '  tile[lid] = 0;',
    '  sync.workgroup();',
    '  const v = input.get(gpu.globalIdX()) ?? 0;',
    '  atomic.add(tile, v & 63, 1);',
    '  sync.workgroup();',
    '  atomic.add(bins, lid, tile[lid]);',
    '}',
  ].join("\n"),
};

const FFI_SRC = {
  struct: [
    'import * as unsafe from "tachyon:unsafe";',
    '',
    '//@tachyon struct repr(C)',
    'class Vec3 {',
    '  //@tachyon field f32',
    '  x = 0;',
    '  //@tachyon field f32',
    '  y = 0;',
    '  //@tachyon field f32',
    '  z = 0;',
    '}',
    '',
    '// Byte-exact LP64 C layout in interpreter & AOT — zero marshaling',
    'const pts = unsafe.allocArray(Vec3, 1024);',
    'pts[0].x = 1.5;',
    'const ptr: unsafe.Ptr<Vec3> = unsafe.ptrOf(pts);',
    'console.log(unsafe.sizeof<Vec3>()); // 12 bytes',
  ].join("\n"),
  dlopen: [
    'import { dlopen, suffix } from "xmas:ffi";',
    '',
    '// Zero libffi — built-in global_asm! SysV ABI trampoline',
    'const lib = dlopen("libm." + suffix, {',
    '  hypot: { args: ["f64", "f64"], returns: "f64" },',
    '  cos:   { args: ["f64"],        returns: "f64" },',
    '});',
    '',
    'console.log(lib.symbols.hypot(3.0, 4.0)); // 5',
    'lib.close();',
  ].join("\n"),
  callback: [
    'import { dlopen, JSCallback, ptr } from "xmas:ffi";',
    '',
    '// Pass JS closures into C qsort() or background C threads',
    'const cmp = new JSCallback(',
    '  (a, b) => a - b,',
    '  { args: ["i32", "i32"], returns: "i32" }',
    ');',
    '',
    'const arr = new Int32Array([42, 7, 19, 1]);',
    'libc.symbols.qsort(ptr(arr), arr.length, 4, cmp.ptr);',
    'cmp.close();',
  ].join("\n"),
};

function wireTabs(tabsId, codeId, map) {
  const pre = document.getElementById(codeId);
  const btns = document.querySelectorAll("#" + tabsId + " button");
  btns.forEach((btn) => btn.addEventListener("click", () => {
    btns.forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
    pre.innerHTML = highlight(map[btn.dataset.tab]);
  }));
  pre.innerHTML = highlight(map[btns[0].dataset.tab]);
}
wireTabs("gpu-tabs", "gpu-code", GPU_SRC);
wireTabs("ffi-tabs", "ffi-code", FFI_SRC);

// Benchmark table
const BENCHES = [
  { name: "shape-objfield", cat: "objects", t: 2.6, n: 45.5, b: 4.5, r: 17.50 },
  { name: "intloop", cat: "compute", t: 125.9, n: 504.0, b: 588.1, r: 4.00 },
  { name: "closures", cat: "objects", t: 73.8, n: 289.6, b: 131.4, r: 3.92 },
  { name: "generators", cat: "async", t: 19.7, n: 68.0, b: 28.8, r: 3.45 },
  { name: "tree_gc", cat: "objects", t: 18.5, n: 59.2, b: 11.0, r: 3.20 },
  { name: "fib", cat: "compute", t: 149.5, n: 308.2, b: 200.6, r: 2.06 },
  { name: "mapfilter", cat: "objects", t: 121.2, n: 242.1, b: 190.1, r: 2.00 },
  { name: "floatloop", cat: "compute", t: 235.9, n: 422.6, b: 247.8, r: 1.79 },
  { name: "str_slice_regex", cat: "json", t: 30.8, n: 49.6, b: 7.9, r: 1.61 },
  { name: "matmul", cat: "compute", t: 280.2, n: 377.8, b: 450.3, r: 1.35 },
  { name: "arrayops", cat: "compute", t: 458.9, n: 612.5, b: 741.0, r: 1.33 },
  { name: "json_stringify", cat: "json", t: 143.1, n: 186.4, b: 108.4, r: 1.30 },
  { name: "inline_sra", cat: "objects", t: 47.0, n: 59.1, b: 22.5, r: 1.26 },
  { name: "sieve", cat: "compute", t: 476.5, n: 596.9, b: 326.4, r: 1.25 },
  { name: "json_parse", cat: "json", t: 152.1, n: 189.0, b: 54.6, r: 1.24 },
  { name: "async_await", cat: "async", t: 68.4, n: 81.2, b: 32.4, r: 1.19 },
  { name: "nbody", cat: "compute", t: 229.6, n: 253.1, b: 214.7, r: 1.10 },
  { name: "quicksort", cat: "compute", t: 208.1, n: 225.6, b: 164.0, r: 1.08 },
];
function renderTable(cat) {
  const rows = cat === "all" ? BENCHES : BENCHES.filter((x) => x.cat === cat);
  document.getElementById("bench-tbody").innerHTML = rows.map((x) =>
    "<tr><td><code>" + x.name + "</code></td>" +
    '<td class="num"><strong>' + x.t.toFixed(1) + " ms</strong></td>" +
    '<td class="num">' + x.n.toFixed(1) + " ms</td>" +
    '<td class="num">' + x.b.toFixed(1) + " ms</td>" +
    '<td class="num win">' + x.r.toFixed(2) + "×</td></tr>"
  ).join("");
}
document.querySelectorAll("#bench-filters button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#bench-filters button").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
    renderTable(btn.dataset.cat);
  });
});
renderTable("all");
