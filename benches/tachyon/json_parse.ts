// JSON.parse across 0.1KB, 1KB, and 4KB payloads.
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

const sSmall = JSON.stringify(makePayload(100));
const sMed = JSON.stringify(makePayload(1024));
const sLarge = JSON.stringify(makePayload(4096));

let acc = 0;
for (let i = 0; i < 60000; i++) {
  const p = JSON.parse(sSmall);
  acc = (acc + p.id + p.tags.length) % 1000000007;
}
for (let i = 0; i < 15000; i++) {
  const p = JSON.parse(sMed);
  acc = (acc + p.items.length + p.items[0].id) % 1000000007;
}
for (let i = 0; i < 5000; i++) {
  const p = JSON.parse(sLarge);
  acc = (acc + p.items.length + p.items[p.items.length - 1].id) % 1000000007;
}

console.log("json_parse", sSmall.length, sMed.length, sLarge.length, acc);
