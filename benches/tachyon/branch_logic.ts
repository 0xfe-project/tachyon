// High-frequency branching with &&, ||, !, short-circuit value expressions, and guarded reads.
const N = 256;
const data: number[] = [];
let seed = 1337;
for (let i = 0; i < N; i++) {
  seed = (seed * 48271) % 2147483647;
  data.push(seed % 1000);
}

let acc = 0;
let hits = 0;
let x = 1;

for (let i = 0; i < 15000000; i++) {
  x = (x * 48271) % 2147483647;
  const a = x & 255;
  const b = (x >> 8) & 255;
  const c = (x >> 16) & 15;

  // Multi-way && chain in if condition
  if (a > 40 && a < 220 && b > 30 && b < 230 && c !== 7) {
    acc += a - b;
    hits++;
  } else if ((a < 20 || a > 240) && (b < 25 || c === 3 || c === 11)) {
    acc -= c + 1;
  }

  // Negated compound condition + guarded array lookup
  const idx = a + (c & 7);
  if (!(c === 0 || c === 15) && idx < N && (data[idx] > 400 || data[b] < 200)) {
    acc += data[idx] & 31;
  }

  // Value-returning short-circuit && and ||
  const v1 = (a > 128 && b) || (c + 1);
  const v2 = (b < 64 || a) && (c | 1);
  const v3 = (a < 100 && b > 100) ? (a ^ b) : (a | c);
  acc = (acc + v1 + v2 + v3) % 1000000007;
}

console.log("branch_logic", acc, hits, x);
