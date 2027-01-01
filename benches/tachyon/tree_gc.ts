interface Node {
  left: Node | null;
  right: Node | null;
  val: number;
}

function makeTree(depth: number, val: number): Node {
  if (depth === 0) {
    return { left: null, right: null, val };
  }
  return {
    left: makeTree(depth - 1, val - 1),
    right: makeTree(depth - 1, val + 1),
    val,
  };
}

function checkTree(node: Node | null): number {
  if (node === null) return 0;
  return node.val + checkTree(node.left) - checkTree(node.right);
}

let total = 0;
for (let i = 0; i < 40; i++) {
  let t = makeTree(12, i);
  total += checkTree(t);
}
console.log(total);
