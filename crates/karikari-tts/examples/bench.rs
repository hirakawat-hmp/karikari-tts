//! Speaking on one thread, the median of five runs: bench MODELS TEXT_FILE READER. web/bench/compare.mjs reads it.
use std::path::Path;
use std::time::Instant;

use karikari_tts::{Options, Reader};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let engine = karikari_tts::engine(Reader::from_folder(Path::new(&args[1]), &args[3])?)?;
    let text = std::fs::read_to_string(&args[2])?;
    let options = Options { threads: 1, ..Options::default() };
    let mut speeds = Vec::new();
    for _ in 0..5 {
        let start = Instant::now();
        let samples = engine.speak(&text, &options)?.len();
        speeds.push(samples as f64 / f64::from(engine.sample_rate()) / start.elapsed().as_secs_f64());
    }
    speeds.sort_by(f64::total_cmp);
    println!("{:.1}", speeds[2]);
    Ok(())
}
