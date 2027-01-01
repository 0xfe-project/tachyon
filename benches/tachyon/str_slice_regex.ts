function run(iters: number): number {
  let chunk = "abcdefghijklmnopqrstuvwxyz0123456789_fooXbar_ABCDEFGHIJKLMNOPQRSTUVWXYZ_";
  let big = chunk.repeat(64);
  let re = /foo.bar/;
  let hits = 0;
  for (let i = 0; i < iters; i++) {
    let off = (i * 17) % 1024;
    let sub = big.slice(off, off + 256);
    if (re.test(sub)) {
      hits += sub.length;
    }
  }
  return hits;
}

console.log(run(120_000));
