// Async/await coroutine benchmark: awaited microtask loops and nested async function chains.
async function leafStep(x: number): Promise<number> {
  const v = await Promise.resolve(x);
  return (v * 3 + 7) % 1000000007;
}

async function chainStep(x: number): Promise<number> {
  const a = await leafStep(x);
  const b = await leafStep(a + 1);
  return (a + b) % 1000000007;
}

async function runAwaitLoop(n: number): Promise<number> {
  let acc = 1;
  for (let i = 0; i < n; i++) {
    const v = await Promise.resolve((acc + i) % 1000000007);
    acc = (acc + v) % 1000000007;
  }
  return acc;
}

async function runNestedChain(n: number): Promise<number> {
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const r = await chainStep(i);
    sum = (sum + r) % 1000000007;
  }
  return sum;
}

async function main(): Promise<void> {
  const a = await runAwaitLoop(200000);
  const b = await runNestedChain(100000);
  console.log("async_await", a, b);
}

main();
