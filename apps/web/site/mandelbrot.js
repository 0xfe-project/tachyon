// mandelbrot_aot.js: compiled ahead-of-time to Wasm32 by Tachyon (NJVM-IR + njvm-link).
// Writes 16-bit shade codes directly into Wasm linear memory at byte offset 0:
// 0 = inside the set, 1-255 = smooth shade, 256 = KEEP (computed in an earlier pass).

var KEEP = 256;
var viewWidth = 0;
var viewHeight = 0;
var viewCx = 0;
var viewCy = 0;
var viewScale = 0;
var viewMaxIter = 0;
var viewFirstStep = 0;
var totalIterations = 0;

function setView(width, height, cx, cy, span, maxIter, firstStep) {
  viewWidth = width;
  viewHeight = height;
  viewCx = cx;
  viewCy = cy;
  viewScale = span / width;
  viewMaxIter = maxIter;
  viewFirstStep = firstStep;
  totalIterations = 0;
  return 0;
}

function getIterations() {
  return totalIterations;
}

function shade(n, m) {
  var smooth = n + 1 - Math.log(Math.log(m) / 2) / Math.LN2;
  var f = (Math.sqrt(Math.max(0, smooth)) * 0.45) % 1;
  return 1 + Math.floor((1 - Math.abs(2 * f - 1)) * 254);
}

function renderBand(step, y0, rows) {
  var w = viewWidth;
  var h = viewHeight;
  var maxIter = viewMaxIter;
  var scale = viewScale;
  var coarse = step * 2;
  var ptr = 0;
  var y = y0;
  while (y < y0 + rows && y < h) {
    var ci = viewCy + (y - h / 2) * scale;
    var oldRow = step < viewFirstStep && y % coarse === 0;
    var x = 0;
    while (x < w) {
      if (oldRow && x % coarse === 0) {
        __wasm_store_u16(ptr, KEEP);
      } else {
        var cr = viewCx + (x - w / 2) * scale;
        var zr = 0;
        var zi = 0;
        var zr2 = 0;
        var zi2 = 0;
        var n = 0;
        while (n < maxIter && zr2 + zi2 <= 256) {
          zi = 2 * zr * zi + ci;
          zr = zr2 - zi2 + cr;
          zr2 = zr * zr;
          zi2 = zi * zi;
          n = n + 1;
        }
        totalIterations = totalIterations + n;
        var c = n === maxIter ? 0 : shade(n, zr2 + zi2);
        __wasm_store_u16(ptr, c);
      }
      ptr = ptr + 2;
      x = x + step;
    }
    y = y + step;
  }
  return ptr / 2;
}
