"use strict";
import * as unsafe from "tachyon:unsafe";

//@tachyon-struct
class Point {
  x: number = 1.5;
  y: number = -2.5;
  //@tachyon-field i32
  id: number = 42;

  constructor(x?: number, y?: number) {
    if (x !== undefined) this.x = x;
    if (y !== undefined) this.y = y;
  }

  sum(): number {
    return this.x + this.y + this.id;
  }
}

const p = new Point(3.0, 4.0);
if (!(p instanceof Point)) throw new Error("instanceof failed");
if (p.sum() !== 49) throw new Error("method failed: " + p.sum());

// Sealed & non-extensible invariants
if (Object.isExtensible(p)) throw new Error("must not be extensible");
if (!Object.isSealed(p)) throw new Error("must be sealed");
if (Object.isFrozen(p)) throw new Error("should not be frozen initially");

// Object.keys / values / entries / JSON / spread / for..in
if (Object.keys(p).join(",") !== "x,y,id") throw new Error("keys failed");
if (Object.values(p).join(",") !== "3,4,42") throw new Error("values failed");
if (JSON.stringify(p) !== '{"x":3,"y":4,"id":42}') throw new Error("JSON failed: " + JSON.stringify(p));
const copy = { ...p };
if (copy.x !== 3 || copy.y !== 4 || copy.id !== 42) throw new Error("spread failed");

const forInKeys: string[] = [];
for (const k in p) forInKeys.push(k);
if (forInKeys.join(",") !== "x,y,id") throw new Error("for..in failed: " + forInKeys.join(","));

// Object.assign into struct
Object.assign(p, { x: 10, id: 7 });
if (p.x !== 10 || p.id !== 7) throw new Error("Object.assign failed");

// Unknown property assignment in strict mode must throw TypeError
let threwUnknown = false;
try { (p as any).extra = 1; } catch (e) { threwUnknown = e instanceof TypeError; }
if (!threwUnknown) throw new Error("expected TypeError on unknown prop");

// delete declared field in strict mode must throw TypeError
let threwDelete = false;
try { delete (p as any).x; } catch (e) { threwDelete = e instanceof TypeError; }
if (!threwDelete) throw new Error("expected TypeError on delete");

// Object.freeze prevents further writes
Object.freeze(p);
if (!Object.isFrozen(p)) throw new Error("expected isFrozen=true");
let threwFrozen = false;
try { p.x = 99; } catch (e) { threwFrozen = e instanceof TypeError; }
if (!threwFrozen || p.x !== 10) throw new Error("expected TypeError on frozen write");

print("03_class_object_js:OK");
