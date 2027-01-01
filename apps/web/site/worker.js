// worker.js: the browser host. It loads mandelbrot_aot.wasm (compiled ahead-of-time
// from mandelbrot.js by Tachyon AOT -> NJVM-IR -> njvm-link) and streams each band.
"use strict";

const STEPS = [8, 4, 2, 1];
const BAND_POINTS = 16000;
let wasm = null;
let currentJob = 0;

async function boot() {
  const start = performance.now();
  const res = await fetch("./mandelbrot_aot.wasm");
  const bytes = await res.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, { env: { log: Math.log } });
  wasm = instance.exports;
  postMessage({
    type: "ready",
    loadMs: performance.now() - start,
    version: "0.5.0",
    commit: "njvm-aot · " + bytes.byteLength + " B",
  });
}

async function render(job) {
  const { id, width, height, cx, cy, span, maxIter } = job;
  wasm.setView(width, height, cx, cy, span, maxIter, STEPS[0]);
  let engineMs = 0, done = 0;
  for (const step of STEPS) {
    const rows = step * Math.max(1, Math.floor(BAND_POINTS / Math.ceil(width / step)));
    for (let y0 = 0; y0 < height; y0 += rows) {
      if (id !== currentJob) return;
      const start = performance.now();
      const count = wasm.renderBand(step, y0, rows);
      engineMs += performance.now() - start;
      const iterations = wasm.getIterations();
      const shades = new Uint16Array(wasm.memory.buffer, 0, count).slice();
      done += countNew(shades);
      postMessage(
        { type: "band", id, step, y0, rows, shades, engineMs, iterations, progress: done / (width * height) },
        [shades.buffer]
      );
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
  postMessage({ type: "done", id });
}

function countNew(shades) {
  let n = 0;
  for (let i = 0; i < shades.length; i++) if (shades[i] !== 256) n++;
  return n;
}

const booted = boot().catch((error) => postMessage({ type: "error", message: String(error.message || error) }));

onmessage = async ({ data: job }) => {
  currentJob = job.id;
  await booted;
  if (!wasm) return;
  try {
    await render(job);
  } catch (error) {
    postMessage({ type: "error", id: job.id, message: String(error.message || error) });
  }
};
