// JSON.stringify across 0.1KB, 1KB, and 4KB payloads.
function makePayload(targetBytes: number): any {
  if (targetBytes <= 128) {
    return {
      id: 12345,
      name: "alice",
      active: true,
      score: 98.5,
      tags: ["a", "b", "c"],
      meta: null,
    };
  }
  const items: any[] = [];
  let i = 0;
  while (JSON.stringify({ items }).length < targetBytes) {
    items.push({
      id: 1000 + i,
      user: "user_" + i,
      active: (i & 1) === 0,
      score: ((i * 17) % 100) + 0.25,
      tags: ["alpha", "beta", "gamma"],
    });
    i++;
  }
  return { items };
}

const oSmall = makePayload(100);
const oMed = makePayload(1024);
const oLarge = makePayload(4096);

let acc = 0;
for (let i = 0; i < 150000; i++) {
  const s = JSON.stringify(oSmall);
  acc = (acc + s.length) % 1000000007;
}
for (let i = 0; i < 40000; i++) {
  const s = JSON.stringify(oMed);
  acc = (acc + s.length) % 1000000007;
}
for (let i = 0; i < 15000; i++) {
  const s = JSON.stringify(oLarge);
  acc = (acc + s.length) % 1000000007;
}

console.log("json_stringify", acc);
