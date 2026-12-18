//! Representation learning on synthetic L3 data, in Rust with Burn.
//!
//!   # supervised baseline, and self-supervised masked-step pretraining
//!   cargo run --release -p lob-ml -- train data --out runs/sup
//!   cargo run --release -p lob-ml -- train data --objective masked --out runs/mae
//!
//!   # transfer test: never train on Hawkes, then test on it
//!   cargo run --release -p lob-ml -- train data --objective masked --holdout hawkes --out runs/mae-no-hawkes
//!
//!   # GPU: bf16, two devices, and data that does not fit in memory (needs --features cuda or wgpu)
//!   cargo run --release -p lob-ml --features cuda -- train data --precision bf16 --gpus 2 \
//!     --batch 1024 --pool-episodes 200 --objective masked --out runs/big
//!
//!   # re-run the frozen-representation evaluation on a saved run
//!   cargo run --release -p lob-ml -- probe runs/mae data
//!
//! Every run ends with the same evaluation: linear probes on the FROZEN representation
//! (direction, and the simulator's hidden state), against an untrained encoder and raw
//! features. That table is how supervised and self-supervised runs are compared.

mod arch;
mod blocks;
mod cache;
mod dataset;
mod engine;
mod feature;
mod features;
mod gpu;
mod masked;
mod model;
mod precision;
mod probe;
mod rng;
mod ssd;
mod train;

use clap::{Args, Parser, Subcommand};
use dataset::Dataset;
use lob_proto::ModelKind;
use precision::Precision;
use std::{collections::BTreeMap, path::PathBuf};
use train::TrainCfg;

#[derive(Parser)]
#[command(about = "Train and evaluate models on synthetic L3 data")]
struct Cli {
  #[command(subcommand)]
  cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
  /// List presets, or print one (or a file) as TOML to use as a starting point
  Arch { spec: Option<String> },
  /// Train, evaluate and probe
  Train(TrainArgs),
  /// Featurise every episode and store the cache (later runs then skip the slow replay)
  Cache {
    /// directory of ep-* episodes (as written by lob-gen)
    data: PathBuf,
  },
  /// Re-run the frozen-representation evaluation on a saved run
  Probe {
    /// run directory written by `train`
    run: PathBuf,
    /// directory of ep-* episodes (as written by lob-gen)
    data: PathBuf,
  },
}

#[derive(Args)]
struct TrainArgs {
  /// architecture: a preset (cnn, transformer, mamba, bimamba, hybrid) or a .toml/.json file
  #[arg(long, default_value = "cnn")]
  arch: String,
  /// directory of ep-* episodes (as written by lob-gen)
  data: PathBuf,
  #[arg(long, default_value = "runs/baseline")]
  out: PathBuf,
  /// supervised (direction + move labels) or masked (self-supervised, no labels)
  #[arg(long, default_value = "supervised")]
  objective: String,
  /// train on all simulator models except this one and test on it:
  /// stylized | hawkes | agents | queue-reactive
  #[arg(long)]
  holdout: Option<String>,
  /// steps of history per sample (each step is one latent-grid period, 100 ms by default)
  #[arg(long, default_value_t = 50)]
  window: usize,
  /// horizon of the direction labels, in steps
  #[arg(long, default_value_t = 10)]
  horizon: usize,
  #[arg(long, default_value_t = 2000)]
  steps: usize,
  #[arg(long, default_value_t = 64)]
  batch: usize,
  #[arg(long, default_value_t = 1e-3)]
  lr: f64,
  #[arg(long, default_value_t = 64)]
  channels: usize,
  #[arg(long, default_value_t = 64)]
  embed: usize,
  /// share of moves labelled "flat" (sets the threshold from the training data)
  #[arg(long, default_value_t = 0.34)]
  flat_frac: f64,
  /// supervised only: weight of the move-regression loss next to the direction loss
  #[arg(long, default_value_t = 0.1)]
  reg_weight: f64,
  /// masked only: share of steps hidden in each window
  #[arg(long, default_value_t = 0.3)]
  mask_ratio: f64,
  /// masked only: length of each hidden span, in steps
  #[arg(long, default_value_t = 8)]
  mask_span: usize,
  #[arg(long, default_value_t = 1)]
  seed: u64,
  #[arg(long, default_value_t = 250)]
  eval_every: usize,
  /// only use the first N episodes
  #[arg(long)]
  max_episodes: Option<usize>,
  /// also use episodes the generator flagged as unhealthy
  #[arg(long)]
  include_flagged: bool,
  /// ignore and do not write the feature cache (cannot be combined with streaming)
  #[arg(long)]
  no_cache: bool,
  /// number representation on the device: f32, bf16 or f16 (half precision needs a GPU build)
  #[arg(long, default_value = "f32")]
  precision: String,
  /// multiplies the loss before backpropagation; mainly for f16 (try 128)
  #[arg(long, default_value_t = 1.0)]
  loss_scale: f32,
  /// number of GPUs to train on in parallel (--batch is split across them)
  #[arg(long, default_value_t = 1)]
  gpus: usize,
  /// stream data: keep only this many training episodes in memory and on the device at a time.
  /// 0 keeps every training episode resident
  #[arg(long, default_value_t = 0)]
  pool_episodes: usize,
  /// when streaming, steps to train on a pool before swapping in a fresh random one
  #[arg(long, default_value_t = 200)]
  pool_steps: usize,
  /// evaluate on at most this many episodes per split part (0 = all; 32 when streaming)
  #[arg(long, default_value_t = 0)]
  eval_episodes: usize,
}

fn parse_kind(s: &str) -> Result<ModelKind, String> {
  match s.to_lowercase().as_str() {
    "stylized" => Ok(ModelKind::Stylized),
    "hawkes" => Ok(ModelKind::Hawkes),
    "agents" | "agent-based" => Ok(ModelKind::Agents),
    "queue-reactive" | "qr" => Ok(ModelKind::QueueReactive),
    _ => Err(format!(
      "unknown model '{s}' (stylized, hawkes, agents or queue-reactive)"
    )),
  }
}

fn show_arch(spec: Option<String>) -> Result<(), Box<dyn std::error::Error>> {
  match spec {
    None => println!("presets: {}", arch::PRESETS.join(", ")),
    Some(s) => println!("{}", toml::to_string_pretty(&arch::resolve(&s)?)?),
  }
  Ok(())
}

fn main() {
  let result = match Cli::parse().cmd {
    Cmd::Arch { spec } => show_arch(spec),
    Cmd::Train(a) => run_train(a),
    Cmd::Cache { data } => build_cache(&data),
    Cmd::Probe { run, data } => train::probe_saved(&run, &data),
  };
  if let Err(e) = result {
    eprintln!("error: {e}");
    std::process::exit(1);
  }
}

fn run_train(a: TrainArgs) -> Result<(), Box<dyn std::error::Error>> {
  if a.objective != "supervised" && a.objective != "masked" {
    return Err(
      format!(
        "unknown objective '{}': use supervised or masked",
        a.objective
      )
      .into(),
    );
  }
  let precision: Precision = a.precision.parse()?;
  if a.gpus == 0 {
    return Err("--gpus must be at least 1".into());
  }
  if a.batch < a.gpus {
    return Err(format!("--batch {} is smaller than --gpus {}", a.batch, a.gpus).into());
  }
  // light loading keeps only the small per-episode data resident; features come from the cache on demand
  let light = a.pool_episodes > 0 || a.eval_episodes > 0;
  if light && a.no_cache {
    return Err("--no-cache cannot be combined with --pool-episodes or --eval-episodes".into());
  }
  let mut ds = Dataset::load(
    &a.data,
    a.window,
    a.horizon,
    a.include_flagged,
    a.max_episodes,
    !a.no_cache,
    light,
  )?;
  if ds.eps.len() < 4 {
    return Err(format!("need at least 4 usable episodes, found {}", ds.eps.len()).into());
  }
  let mut by_kind: BTreeMap<&str, usize> = BTreeMap::new();
  for e in &ds.eps {
    *by_kind.entry(e.kind.info().name).or_default() += 1;
  }
  println!("{} episodes: {by_kind:?}", ds.eps.len());

  let split = match &a.holdout {
    Some(h) => {
      let kind = parse_kind(h)?;
      ds.split_holdout(kind, a.seed).ok_or_else(|| {
        format!("--holdout {h} needs episodes of that model plus at least 3 of other models; generate with --model all")
      })?
    }
    None => ds.split(a.seed),
  };
  println!(
    "split by episode: {} train, {} val, {} test{}",
    split.train.len(),
    split.val.len(),
    split.test.len(),
    a.holdout
      .as_ref()
      .map_or(String::new(), |h| format!(" (test = every {h} episode)"))
  );

  let spec = arch::resolve(&a.arch)?;
  let channels = spec.channels.unwrap_or(a.channels);
  let embed = spec.embed.unwrap_or(a.embed);
  spec.validate(spec.width(channels, features::N_FEATURES), a.window)?;

  let cfg = TrainCfg {
    objective: a.objective.clone(),
    holdout: a.holdout.clone(),
    steps: a.steps,
    batch: a.batch,
    lr: a.lr,
    channels,
    embed,
    arch: spec,
    flat_frac: a.flat_frac,
    reg_weight: a.reg_weight,
    mask_ratio: a.mask_ratio.clamp(0.05, 0.9),
    mask_span: a.mask_span.max(1),
    seed: a.seed,
    eval_every: a.eval_every.max(1),
    include_flagged: a.include_flagged,
    precision,
    loss_scale: a.loss_scale,
    gpus: a.gpus,
    pool_episodes: a.pool_episodes,
    pool_steps: a.pool_steps.max(1),
    eval_episodes: a.eval_episodes,
  };
  if a.objective == "masked" {
    masked::train_masked(&mut ds, &split, &cfg, &a.out)
  } else {
    train::train(&mut ds, &split, &cfg, &a.out)
  }
}

fn build_cache(data: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
  let started = std::time::Instant::now();
  let ds = Dataset::load(data, 50, 10, true, None, true, false)?;
  let steps: usize = ds.eps.iter().map(|e| e.steps).sum();
  println!(
    "{} episodes, {} steps featurised in {:.1}s; cache files are features-v1.bin in each episode folder",
    ds.eps.len(),
    steps,
    started.elapsed().as_secs_f64()
  );
  Ok(())
}
