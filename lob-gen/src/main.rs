//! Headless synthetic-data generator.
//!
//!   cargo run --release -p lob-gen -- --out data --episodes 64 --duration 600
//!
//! Episodes are independent and seeded from (--seed, episode index), so output is
//! identical however many threads run and in whatever order they finish.

mod episode;
mod randomize;

use clap::Parser;
use episode::{run_episode, EpisodeSpec};
use lob_data::Manifest;
use lob_proto::{ModelConfig, ModelKind};
use lob_sim::Draw;
use randomize::{draw_config, Randomize};
use rayon::prelude::*;
use std::{fs, path::PathBuf};

#[derive(Parser, Debug)]
#[command(about = "Generate synthetic L3 limit-order-book data")]
struct Args {
  /// output directory
  #[arg(long, default_value = "data")]
  out: PathBuf,
  /// stylized | hawkes | agents | queue-reactive | all (cycles through the four)
  #[arg(long, default_value = "all")]
  model: String,
  /// scenario name as shown in the app; applies to models that have it, others use defaults
  #[arg(long)]
  preset: Option<String>,
  #[arg(long, default_value_t = 8)]
  episodes: u64,
  /// seconds of simulated time recorded after the warm-up
  #[arg(long, default_value_t = 600.0)]
  duration: f64,
  /// seconds simulated first so the book can fill; still logged, see manifest.warmup_s
  #[arg(long, default_value_t = 60.0)]
  warmup: f64,
  #[arg(long, default_value_t = 1)]
  seed: u64,
  /// none | jitter:<fraction> | full
  #[arg(long, default_value = "jitter:0.3")]
  randomize: String,
  /// latent / observation rows per simulated second
  #[arg(long, default_value_t = 10)]
  latent_hz: u32,
  #[arg(long)]
  threads: Option<usize>,
  /// redraw the parameters up to this many times when an episode fails its health check
  #[arg(long, default_value_t = 3)]
  retries: u32,
}

fn mix(a: u64, b: u64) -> u64 {
  // splitmix64 finaliser
  let mut z = a
    .wrapping_add(b.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    .wrapping_add(0x9E37_79B9_7F4A_7C15);
  z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
  z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
  z ^ (z >> 31)
}

fn kinds(s: &str) -> Result<Vec<ModelKind>, String> {
  Ok(match s.to_lowercase().as_str() {
    "all" => ModelKind::ALL.to_vec(),
    "stylized" => vec![ModelKind::Stylized],
    "hawkes" => vec![ModelKind::Hawkes],
    "agents" | "agent-based" => vec![ModelKind::Agents],
    "queue-reactive" | "qr" => vec![ModelKind::QueueReactive],
    _ => return Err(format!("unknown model '{s}'")),
  })
}

fn run_one(args: &Args, mode: Randomize, kind: ModelKind, index: u64) -> std::io::Result<Manifest> {
  let base = match &args.preset {
    Some(p) => ModelConfig::preset(kind, p),
    None => ModelConfig::new(kind),
  };
  let dir = args.out.join(format!("ep-{index:06}"));
  let mut last = None;
  for attempt in 0..=args.retries as u64 {
    let s = mix(mix(args.seed, index), attempt);
    let spec = EpisodeSpec {
      index,
      seed: s,
      config: draw_config(&base, mode, &mut Draw::new(mix(s, 0xC0FF_EE))),
      warmup_s: args.warmup,
      duration_s: args.duration,
      latent_hz: args.latent_hz,
    };
    let m = run_episode(&spec, &dir)?;
    let ok = m.health.ok;
    last = Some(m);
    if ok {
      break;
    }
  }
  Ok(last.unwrap())
}

fn main() {
  let args = Args::parse();
  let mode: Randomize = args.randomize.parse().unwrap_or_else(|e| {
    eprintln!("{e}");
    std::process::exit(2)
  });
  let kinds = kinds(&args.model).unwrap_or_else(|e| {
    eprintln!("{e}");
    std::process::exit(2)
  });
  if let Some(p) = &args.preset {
    let known = p == "Default"
      || kinds
        .iter()
        .any(|k| k.info().presets.iter().any(|x| x.name == p));
    if !known {
      let names: Vec<&str> = kinds
        .iter()
        .flat_map(|k| k.info().presets.iter().map(|x| x.name))
        .collect();
      eprintln!(
        "unknown preset '{p}'; available: Default, {}",
        names.join(", ")
      );
      std::process::exit(2);
    }
  }
  let has_episodes = fs::read_dir(&args.out).is_ok_and(|rd| {
    rd.filter_map(Result::ok)
      .any(|e| e.file_name().to_string_lossy().starts_with("ep-"))
  });
  if has_episodes {
    eprintln!(
      "{} already contains episodes: delete it or choose another --out",
      args.out.display()
    );
    std::process::exit(2);
  }
  if let Some(t) = args.threads {
    rayon::ThreadPoolBuilder::new()
      .num_threads(t)
      .build_global()
      .ok();
  }
  fs::create_dir_all(&args.out).expect("cannot create output directory");

  let results: Vec<_> = (0..args.episodes)
    .into_par_iter()
    .map(|i| {
      let kind = kinds[i as usize % kinds.len()];
      (kind, run_one(&args, mode, kind, i))
    })
    .collect();

  let (mut ok, mut flagged, mut failed) = (0, 0, 0);
  let mut lines = Vec::new();
  for (i, (kind, r)) in results.iter().enumerate() {
    match r {
      Ok(m) => {
        if m.health.ok {
          ok += 1
        } else {
          flagged += 1
        }
        println!(
          "ep {i:>5}  {:<14} seed {:<20} events {:>9} trades {:>8}  {}",
          kind.info().name,
          m.seed,
          m.n_events,
          m.n_trades,
          if m.health.ok {
            "ok".to_string()
          } else {
            format!("FLAGGED: {}", m.health.issues.join("; "))
          }
        );
        lines.push(serde_json::json!({
          "episode": i, "model": kind.info().name, "seed": m.seed,
          "n_events": m.n_events, "n_trades": m.n_trades,
          "ok": m.health.ok, "issues": m.health.issues,
        }));
      }
      Err(e) => {
        failed += 1;
        eprintln!("ep {i:>5}  {:<14} ERROR: {e}", kind.info().name);
      }
    }
  }
  let summary = serde_json::json!({
    "generator_version": env!("CARGO_PKG_VERSION"),
    "args": format!("{args:?}"),
    "episodes": lines,
  });
  fs::write(
    args.out.join("run.json"),
    serde_json::to_vec_pretty(&summary).unwrap(),
  )
  .unwrap();
  println!(
    "\n{ok} healthy, {flagged} flagged, {failed} failed -> {}",
    args.out.display()
  );
}
