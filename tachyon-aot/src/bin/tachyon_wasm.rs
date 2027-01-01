use std::env;
use std::fs;
use std::path::Path;
use tachyon_aot::wasm_backend::{Wasm32Config, compile_source_to_wasm32};
use tachyon_aot::SourceKind;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: tachyon_wasm <input.js|ts> <output.wasm>");
        std::process::exit(2);
    }
    let input = &args[1];
    let output = &args[2];
    let src = fs::read_to_string(input).expect("read input");
    let kind = if Path::new(input)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e == "ts" || e == "mts" || e == "cts")
    {
        SourceKind::TypeScript
    } else {
        SourceKind::JavaScript
    };
    let bytes = compile_source_to_wasm32(input, &src, kind, &Wasm32Config::default())
        .expect("compile_source_to_wasm32 failed");
    fs::write(output, &bytes).expect("write wasm");
    println!("emitted {} bytes to {output}", bytes.len());
}
