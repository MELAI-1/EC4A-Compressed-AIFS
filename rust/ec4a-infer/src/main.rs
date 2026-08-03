//! EC4A native ONNX inference CLI.
//! Loads a compressed AIFS ONNX graph and runs one forecast from a preprocessed initial state.
//! Deployment differentiator: a native binary with no Python/conda environment.

use anyhow::Result;
use clap::Parser;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(about = "Run compressed AIFS inference from an ONNX model (offline).")]
struct Args {
    /// Path to the exported .onnx model
    #[arg(long)]
    model: String,
    /// Path to the preprocessed initial state (produced by the Python/Polars pipeline)
    #[arg(long)]
    input: String,
    /// Where to write the forecast output
    #[arg(long, default_value = "forecast.bin")]
    output: String,
}

fn main() -> Result<()> {
    let args = Args::parse();

    // 1. Load the ONNX session (CPU).
    //    let session = ort::Session::builder()?.commit_from_file(&args.model)?;

    // 2. Load the initial state tensor from args.input (ndarray).
    // 3. Run inference; 4. write predicted variables to args.output.
    // 5. Report latency + memory.

    let t0 = Instant::now();
    // TODO: wire the ort::Session run once your ONNX export (ec4a.export_onnx) is finalized.
    println!("[ec4a-infer] model={} input={} -> {}", args.model, args.input, args.output);
    println!("[ec4a-infer] elapsed: {:?}", t0.elapsed());
    Ok(())
}
