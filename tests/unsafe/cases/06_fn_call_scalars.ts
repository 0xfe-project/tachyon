import * as unsafe from "tachyon:unsafe";

// 1. >6 integer arguments (tests stack spills)
const sum10 = unsafe.call(
  ABI.abi_sum_10_i64,
  "i64(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)",
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10
);
if (sum10 !== 385) throw new Error("sum10 mismatch: " + sum10);

// 2. >8 float arguments (tests XMM + stack spills)
const sum12 = unsafe.call(
  ABI.abi_sum_12_f64,
  "f64(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)",
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
);
if (sum12 !== 650) throw new Error("sum12 mismatch: " + sum12);

// 3. Mixed integer/float/i8/i16/u32/f32/f64 with both GPR and XMM spills
const mixedSig = unsafe.sig(
  "fn(i32, f64, i16, f32, u32, f64, i64, f32, i8, f64, u64, f64, i32, f64, i32, f64, f64, f64) -> f64"
);
const mixed = unsafe.call(
  ABI.abi_mixed_args,
  mixedSig,
  1, 0.5, 2, 1.5, 3, 2.5, 4, 3.5, 5, 4.5, 6, 5.5, 7, 6.5, 8, 7.5, 8.5, 9.5
);
// ints = 1+2+3+4+5+6+7+8 = 36 -> 3600; flts = 0.5+1.5+2.5+3.5+4.5+5.5+6.5+7.5+8.5+9.5 = 50 -> 3650
if (mixed !== 3650) throw new Error("mixed mismatch: " + mixed);

// 4. Variadic call using structured descriptor
const varSig = unsafe.sig({
  ret: "f64",
  args: ["i32"],
  variadic: ["i32", "f64", "i32", "f64", "i32", "f64"],
});
const vsum = unsafe.call(ABI.abi_variadic_weighted_sum, varSig, 3, 2, 1.5, 3, 2.5, 4, 0.5);
// 2*1.5 + 3*2.5 + 4*0.5 = 3 + 7.5 + 2 = 12.5
if (vsum !== 12.5) throw new Error("variadic mismatch: " + vsum);

// 5. unsafe.bind returns a callable JS function
const boundSum10 = unsafe.bind(
  ABI.abi_sum_10_i64,
  "i64(i64, i64, i64, i64, i64, i64, i64, i64, i64, i64)"
);
if (boundSum10(1, 1, 1, 1, 1, 1, 1, 1, 1, 1) !== 55) {
  throw new Error("bound call mismatch");
}
if (unsafe.fnPtrOf(boundSum10) !== ABI.abi_sum_10_i64) {
  throw new Error("fnPtrOf mismatch");
}

print("06_fn_call_scalars:OK:" + mixed + ":" + vsum);
