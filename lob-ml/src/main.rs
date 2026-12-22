//! Representation learning on synthetic L3 data, in Rust with Burn.
//!
//!   # supervised baseline, and self-supervised masked-step pretraining
//!   cargo run --release -p lob-ml -- train data --out runs/sup
//!   cargo run --release -p lob-ml -- train data --objective masked --out runs/mae
//!
//!   # choose the architecture: a preset (see `arch`) or your own TOML/JSON file
//!   cargo run --release -p lob-ml -- arch                      # list presets
//!   cargo run --release -p lob-ml -- arch mamba3 > my.toml     # print one as a starting point
//!   cargo run --release -p lob-ml -- train data --arch my.toml --out runs/mine
//!
//!   # fine-tune from a masked run (same data, seed and holdout), heads only for the first 200 steps
//!   cargo run --release -p lob-ml -- train data --init-from runs/mae --freeze-steps 200 --out runs/ft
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
mod compare;
mod dataset;
mod detok;
mod edge;
mod engine;
mod event_net;
mod feature;
mod features;
mod gpu;
mod ic;
mod jepa;
mod ledger;
mod masked;
mod meta;
mod model;
mod multi_seed;
mod orders;
mod precision;
mod probe;
mod profile;
mod rng;
mod rollout;
mod ssd;
mod tokens;
mod train;
mod walk_forward;

use clap::{Args, Parser, Subcommand};
use dataset::{Dataset, Split, WalkForward};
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
  /// Check that the order-level tracker agrees with the book (should report 0 disagreements)
  Orders {
    /// directory of ep-* episodes
    data: PathBuf,
    /// only the first N episodes
    #[arg(long, default_value_t = 8)]
    limit: usize,
  },
  /// Run `train` once per seed and report the mean and spread of each metric
  Seeds {
    #[arg(long, value_delimiter = ',', required = true)]
    seeds: Vec<u64>,
    #[arg(long, default_value = "runs/seeds")]
    out: PathBuf,
    /// arguments for `train` after `--`: the data dir and options (not --seed or --out)
    #[arg(last = true)]
    rest: Vec<String>,
  },
  /// Compare saved runs in one table (configurations averaged over seeds and folds)
  Compare {
    /// run folders, or folders that contain runs (searched up to 4 levels down)
    #[arg(required = true)]
    dirs: Vec<PathBuf>,
    /// one row per run instead of per configuration
    #[arg(long)]
    per_run: bool,
    /// sort by: acc, ic, edge, mask, probe, latent, params, time
    #[arg(long)]
    sort: Option<String>,
    /// only runs of this objective: supervised or masked
    #[arg(long)]
    objective: Option<String>,
  },
  /// The negatives ledger: what was tried, what came of it, and why
  Ledger {
    /// the ledger file (commit it with the code)
    #[arg(long, global = true, default_value = "LEDGER.jsonl")]
    file: PathBuf,
    #[command(subcommand)]
    cmd: LedgerCmd,
  },
  /// Time the stages of feature building and the cache read (use --release)
  Profile {
    /// directory of ep-* episodes
    data: PathBuf,
    /// only the first N episodes
    #[arg(long, default_value_t = 4)]
    limit: usize,
    /// repeats per stage; the best one counts
    #[arg(long, default_value_t = 3)]
    repeat: usize,
  },
  /// Tokenizer diagnostic: bin usage, entropies, FIFO check, rejected events
  Tokens {
    data: PathBuf,
    #[arg(long, default_value_t = 8)]
    limit: usize,
  },
  /// Generate continuations with an event model and compare them with the real ones
  Rollout {
    run: PathBuf,
    data: PathBuf,
    #[arg(long, default_value_t = 8)]
    prompts: usize,
    #[arg(long, default_value_t = 1000)]
    events: usize,
    #[arg(long, default_value_t = 1.0)]
    temperature: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
  },
}

#[derive(Subcommand)]
enum LedgerCmd {
  /// Record an experiment; the numbers of its run folders are copied into the entry
  Add {
    title: String,
    /// negative, positive or inconclusive
    #[arg(long, default_value = "negative")]
    verdict: String,
    /// why it did or did not work (required: the reason is the point)
    #[arg(long)]
    why: String,
    #[arg(long, value_delimiter = ',')]
    tag: Vec<String>,
    /// run folders, or folders that contain runs, that the verdict rests on
    #[arg(long, num_args = 1..)]
    runs: Vec<PathBuf>,
  },
  /// List entries, optionally filtered
  List {
    #[arg(long)]
    verdict: Option<String>,
    #[arg(long)]
    tag: Option<String>,
    /// text in the title, reason, tags or configuration names
    #[arg(long)]
    search: Option<String>,
  },
  /// Print one entry with its reason and numbers
  Show { id: u32 },
  /// Print the whole ledger as markdown
  Md,
}

fn run_ledger(file: &std::path::Path, cmd: LedgerCmd) -> Result<(), Box<dyn std::error::Error>> {
  match cmd {
    LedgerCmd::Add {
      title,
      verdict,
      why,
      tag,
      runs,
    } => ledger::add(file, &title, verdict.parse()?, &why, &tag, &runs),
    LedgerCmd::List {
      verdict,
      tag,
      search,
    } => ledger::list(
      file,
      verdict.map(|v| v.parse()).transpose()?,
      tag.as_deref(),
      search.as_deref(),
    ),
    LedgerCmd::Show { id } => ledger::show(file, id),
    LedgerCmd::Md => ledger::markdown(file),
  }
}

#[derive(Args)]
struct TrainArgs {
  /// architecture: a preset (run `lob-ml arch` to list them) or a .toml/.json file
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
  /// extra regression horizons in steps, e.g. 50,100 (the primary is --horizon)
  #[arg(long, value_delimiter = ',')]
  aux_horizons: Vec<usize>,
  /// Huber threshold in standard deviations of each move target
  #[arg(long, default_value_t = 1.0)]
  huber_delta: f64,
  /// supervised: start the encoder from a masked run directory (same data, seed and holdout)
  #[arg(long)]
  init_from: Option<PathBuf>,
  /// with --init-from: train only the heads for this many steps first
  #[arg(long, default_value_t = 0)]
  freeze_steps: usize,
  /// gradient-norm clip, 0 = off
  #[arg(long, default_value_t = 1.0)]
  clip: f32,
  #[arg(long, default_value_t = 1e-4)]
  weight_decay: f32,
  /// switch feature groups off for an ablation: flow, relative
  #[arg(long, value_delimiter = ',')]
  ablate: Vec<String>,
  /// override the architecture's pooling: mean_max, mean or last
  #[arg(long)]
  pool: Option<String>,
  /// seed of the episode split (default: --seed). Fix it to measure initialisation noise alone
  #[arg(long)]
  split_seed: Option<u64>,
  /// round-trip trading cost in ticks, to print the edge net of it (0 = gross only).
  /// Crossing the spread with market orders costs about one spread: the log prints the mean
  #[arg(long, default_value_t = 0.0)]
  cost_ticks: f64,
  /// event objective only: events per input window
  #[arg(long, default_value_t = 512)]
  event_window: usize,
  /// jepa only: starting EMA momentum of the target encoder (rises to 1 along a cosine)
  #[arg(long, default_value_t = 0.99)]
  ema: f64,
  /// walk-forward evaluation with this many folds: episodes in name order are treated as
  /// time, each fold trains on the past and tests on the next block (0 = random split).
  /// Every fold runs in its own process; --wf-fold runs just one
  #[arg(long, default_value_t = 0)]
  walk_forward: usize,
  /// episodes per test block (0 = auto)
  #[arg(long, default_value_t = 0)]
  wf_test: usize,
  /// episodes per validation block (0 = same as the test block)
  #[arg(long, default_value_t = 0)]
  wf_val: usize,
  /// episodes left out between train and validation and between validation and test
  #[arg(long, default_value_t = 0)]
  wf_embargo: usize,
  /// train on at most this many of the most recent episodes (0 = everything before)
  #[arg(long, default_value_t = 0)]
  wf_train_window: usize,
  /// run only this fold, counting from 0 (the oldest test block)
  #[arg(long)]
  wf_fold: Option<usize>,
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
    Cmd::Seeds { seeds, out, rest } => multi_seed::run(&seeds, &out, &rest),
    Cmd::Orders { data, limit } => check_orders(&data, limit),
    Cmd::Compare {
      dirs,
      per_run,
      sort,
      objective,
    } => compare::run(&dirs, per_run, sort.as_deref(), objective.as_deref()),
    Cmd::Ledger { file, cmd } => run_ledger(&file, cmd),
    Cmd::Profile {
      data,
      limit,
      repeat,
    } => profile::run(&data, limit, repeat),
    Cmd::Tokens { data, limit } => tokens::report(&data, limit),
    Cmd::Rollout {
      run,
      data,
      prompts,
      events,
      temperature,
      seed,
    } => rollout::run(&run, &data, prompts, events, temperature, seed),
  };
  if let Err(e) = result {
    eprintln!("error: {e}");
    std::process::exit(1);
  }
}

fn check_orders(data: &std::path::Path, limit: usize) -> Result<(), Box<dyn std::error::Error>> {
  let mut dirs: Vec<_> = std::fs::read_dir(data)?
    .filter_map(|e| e.ok().map(|e| e.path()))
    .filter(|p| {
      p.is_dir()
        && p
          .file_name()
          .is_some_and(|n| n.to_string_lossy().starts_with("ep-"))
    })
    .collect();
  dirs.sort();
  dirs.truncate(limit);
  let (mut checks, mut bad) = (0u64, 0u64);
  for d in &dirs {
    let (c, b) = features::order_agreement(&lob_data::Episode::load(d)?);
    println!(
      "{}: {b} of {c} checks disagree",
      d.file_name().unwrap().to_string_lossy()
    );
    checks += c;
    bad += b;
  }
  if bad == 0 {
    println!("\nthe order tracker agrees with the book on all {checks} checks");
  } else {
    println!(
      "\n{bad} of {checks} checks disagree. Try flipping TRADE_RESTING_IN_AUX in orders.rs; if that does not fix it, the record semantics differ from the assumptions at the top of orders.rs"
    );
  }
  Ok(())
}

/// Everything that can be checked without touching the data, so a typo fails in milliseconds
/// instead of after the episodes have been featurised.
fn check_args(a: &TrainArgs) -> Result<(), String> {
  const OBJECTIVES: [&str; 4] = ["supervised", "masked", "jepa", "event"];
  if !OBJECTIVES.contains(&a.objective.as_str()) {
    return Err(format!(
      "unknown objective '{}': use one of {OBJECTIVES:?}",
      a.objective
    ));
  }
  if a.window == 0 || a.horizon == 0 || a.steps == 0 {
    return Err("--window, --horizon and --steps must be at least 1".into());
  }
  if a.aux_horizons.contains(&0) {
    return Err("--aux-horizons must be at least 1".into());
  }
  if a.gpus == 0 {
    return Err("--gpus must be at least 1".into());
  }
  if a.batch < a.gpus {
    return Err(format!(
      "--batch {} is smaller than --gpus {}",
      a.batch, a.gpus
    ));
  }
  if a.init_from.is_some() && a.objective != "supervised" {
    return Err("--init-from only applies to --objective supervised".into());
  }
  if a.freeze_steps > 0 && a.init_from.is_none() {
    return Err(
      "--freeze-steps needs --init-from (freezing a random encoder would only train the heads)"
        .into(),
    );
  }
  if let Some(h) = &a.holdout {
    parse_kind(h)?;
  }
  // light loading keeps only the small per-episode data resident; features come from the cache on demand
  if (a.pool_episodes > 0 || a.eval_episodes > 0) && a.no_cache {
    return Err("--no-cache cannot be combined with --pool-episodes or --eval-episodes".into());
  }

  if !["supervised", "masked", "jepa"].contains(&a.objective.as_str()) {
    return Err(format!(
      "unknown objective '{}': use supervised, masked or jepa",
      a.objective
    ));
  }

  let wf_opts = a.wf_test > 0
    || a.wf_val > 0
    || a.wf_embargo > 0
    || a.wf_train_window > 0
    || a.wf_fold.is_some();
  if a.walk_forward == 0 && wf_opts {
    return Err("the --wf-* options need --walk-forward N".into());
  }
  if a.walk_forward > 0 {
    if a.holdout.is_some() {
      return Err("--walk-forward and --holdout are different split schemes: use one".into());
    }
    if a.wf_fold.is_some_and(|k| k >= a.walk_forward) {
      return Err(format!(
        "--wf-fold must be below --walk-forward {}",
        a.walk_forward
      ));
    }
  }

  Ok(())
}

fn walk_forward_split(ds: &Dataset, a: &TrainArgs) -> Result<Split, String> {
  ds.check_chronological()?;
  let wf = WalkForward {
    folds: a.walk_forward,
    test: a.wf_test,
    val: a.wf_val,
    embargo: a.wf_embargo,
    train_window: a.wf_train_window,
  };
  let folds = ds.walk_forward(&wf)?;
  let k = a.wf_fold.ok_or("--wf-fold is missing")?;
  let s = folds.get(k).cloned().ok_or("fold index out of range")?;
  let span = |ids: &[usize]| {
    format!(
      "{}..{} ({} episodes)",
      ds.eps[ids[0]].name,
      ds.eps[ids[ids.len() - 1]].name,
      ids.len()
    )
  };
  println!(
    "walk-forward fold {} of {}: train {}, validation {}, test {}",
    k + 1,
    folds.len(),
    span(&s.train),
    span(&s.val),
    span(&s.test)
  );
  Ok(s)
}

fn run_train(a: TrainArgs) -> Result<(), Box<dyn std::error::Error>> {
  check_args(&a)?;
  meta::init(); // capture the git state and command line before the run starts
  if a.walk_forward > 0 && a.wf_fold.is_none() {
    return walk_forward::run_all(a.walk_forward, &a.out, a.init_from.as_deref());
  }
  let precision: Precision = a.precision.parse()?;

  // the architecture is resolved and validated BEFORE the (slow) data load
  let mut spec = arch::resolve(&a.arch)?;
  if let Some(p) = &a.pool {
    spec.pool = p.parse()?;
  }
  let channels = spec.channels.unwrap_or(a.channels);
  let embed = spec.embed.unwrap_or(a.embed);
  spec.validate(spec.width(channels, features::N_FEATURES), a.window)?;
  if a.window > 400 && spec.has_attention() {
    let per_device = a.batch.div_ceil(a.gpus);
    eprintln!(
      "warning: attention at window {w} builds a {w}x{w} score matrix per head per sample (about {gb:.1} GB per layer at {per_device} samples per device with 4 heads, in f32); use mamba/mamba3 or lower --batch",
      w = a.window,
      gb = (per_device * 4 * a.window * a.window * 4) as f64 / 1e9,
    );
  }

  let light = a.pool_episodes > 0 || a.eval_episodes > 0;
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
  ds.set_aux_horizons(a.aux_horizons.clone());
  ds.set_ablation(&a.ablate)?;

  let mut by_kind: BTreeMap<&str, usize> = BTreeMap::new();
  for e in &ds.eps {
    *by_kind.entry(e.kind.info().name).or_default() += 1;
  }
  println!("{} episodes: {by_kind:?}", ds.eps.len());

  let split_seed = a.split_seed.unwrap_or(a.seed);
  let split = if a.walk_forward > 0 {
    walk_forward_split(&ds, &a)?
  } else {
    match &a.holdout {
      Some(h) => {
        let kind = parse_kind(h)?;
        ds.split_holdout(kind, split_seed).ok_or_else(|| {
            format!("--holdout {h} needs episodes of that model plus at least 3 of other models; generate with --model all")
          })?
      }
      None => ds.split(split_seed),
    }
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
    huber_delta: a.huber_delta,
    init_from: a.init_from.clone(),
    freeze_steps: a.freeze_steps,
    clip: a.clip,
    weight_decay: a.weight_decay,
    cost_ticks: a.cost_ticks.max(0.0),
    event_window: a.event_window.max(8),
    ema: a.ema.clamp(0.0, 0.9999),
  };
  match a.objective.as_str() {
    "masked" => masked::train_masked(&mut ds, &split, &cfg, &a.out),
    "event" => event_net::train_event(&mut ds, &split, &cfg, &a.out),
    "jepa" => jepa::train_jepa(&mut ds, &split, &cfg, &a.out),
    _ => train::train(&mut ds, &split, &cfg, &a.out),
  }
}

fn build_cache(data: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
  let started = std::time::Instant::now();
  // light: each episode's features are written to the cache and then dropped, so memory
  // stays flat however many episodes there are
  let ds = Dataset::load(data, 50, 10, true, None, true, true)?;
  let steps: usize = ds.eps.iter().map(|e| e.steps).sum();
  println!(
    "{} episodes, {} steps featurised in {:.1}s; cache files are {} in each episode folder",
    ds.eps.len(),
    steps,
    started.elapsed().as_secs_f64(),
    cache::CACHE_FILE
  );
  Ok(())
}
