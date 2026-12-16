// cargo run --release -p tachyon-frontend --features phase-timing --example phases
#[cfg(not(feature = "phase-timing"))]
fn main() {
    eprintln!("Enable phase-timing");
}
#[cfg(feature = "phase-timing")]
fn main() {
    use tachyon_frontend::*;
    println!("ns per group: parser binder checks metadata projection emit shared");
    for ts in [false, true] {
        for n in [1, 1000] {
            let t = if ts { ": number" } else { "" };
            let s=(0..n).map(|i|format!("function sum{i}(limit{t}){t} {{ let total{t}=0; for(let j=0;j<limit;j++) total+=j*j; return total; }} const answer{i}=sum{i}(10);\n")).collect::<String>();
            let f = if ts { "bench.ts" } else { "bench.js" };
            for exec in [false, true] {
                for _ in 0..8 {
                    take_phase_times();
                    for _ in 0..5000 / n {
                        let k = SourceKind::from_filename(f);
                        if exec {
                            std::hint::black_box(
                                execution_source(f, &s, k, ParseGoal::Script).unwrap(),
                            );
                        } else {
                            std::hint::black_box(lower(f, &s, k, ParseGoal::Script).unwrap());
                        }
                    }
                    println!("{f} {n} {exec} {:?}", take_phase_times().map(|t| t / 5000));
                }
            }
        }
    }
}
