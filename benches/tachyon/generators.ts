// Generator coroutine benchmark: stateful LCG & Fibonacci yield/resume loops + two-way next(v) accumulator.
function* lcgGen(seed: number, count: number): Generator<number, number, void> {
  let x = seed;
  for (let i = 0; i < count; i++) {
    x = (x * 48271) % 2147483647;
    yield x;
  }
  return x;
}

function* twoWayAccum(limit: number): Generator<number, number, number> {
  let acc = 0;
  for (let i = 0; i < limit; i++) {
    const delta = yield acc;
    acc = (acc + delta + i) % 1000000007;
  }
  return acc;
}

function runLcg(n: number): number {
  const g = lcgGen(12345, n);
  let sum = 0;
  while (true) {
    const r = g.next();
    if (r.done) {
      sum = (sum + r.value) % 1000000007;
      break;
    }
    sum = (sum + r.value) % 1000000007;
  }
  return sum;
}

function runTwoWay(n: number): number {
  const g = twoWayAccum(n);
  let r = g.next();
  let total = 0;
  let k = 1;
  while (!r.done) {
    total = (total + r.value) % 1000000007;
    r = g.next(k);
    k = (k * 3 + 1) % 997;
  }
  return (total + r.value) % 1000000007;
}

const a = runLcg(500000);
const b = runTwoWay(500000);
console.log("generators", a, b);
