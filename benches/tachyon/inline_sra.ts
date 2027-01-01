function clampStep(a: number, b: number, hi: number): number {
  let s = a + b;
  if (s > hi) {
    return hi;
  }
  let d = s * 2;
  return d - 1;
}

function pairScore(x: number, y: number): number {
  let inner = { v: x + y };
  let outer = { a: inner, b: y - x };
  return outer.a.v + outer.b;
}

function run(n: number): number {
  let acc = 0;
  for (let i = 0; i < n; i++) {
    let p = { x: i, y: i + 3 };
    let v = clampStep(p.x & 255, p.y & 255, 400);
    acc += v + pairScore(p.x & 63, p.y & 63);
  }
  return acc;
}

console.log(run(5_000_000));
