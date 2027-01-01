function run(n: number): number {
  let sum = 0;
  let last = { a: 1, b: 2, c: 3, tag: 0 };
  for (let i = 0; i < n; i++) {
    let next = { a: last.a + 1, b: last.b + 2, c: last.c + 3, tag: 42 };
    let cloned = { a: next.a, b: next.b, c: next.c, tag: next.tag };
    sum += (cloned.a & 15) + (cloned.b & 15) + (cloned.c & 15);
    last = cloned;
  }
  return sum + last.tag;
}

console.log(run(1_500_000));
