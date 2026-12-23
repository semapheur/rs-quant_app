//! Dataset quality report for generated L3 data.
//!
//!   cargo run --release -p lob-report -- data
//!
//! Writes report.md (dataset card), report.json and episodes.csv next to the data
//! (or into --out). Exits with status 1 if any event log fails the replay integrity check.

mod metrics;
mod realism;
mod reference;
mod report;

use clap::Parser;
use lob_data::Episode;
use lob_proto::parse_interval;
use metrics::{compute, EpisodeMetrics, Opts};
use rayon::prelude::*;
use std::{fs, path::PathBuf};

#[derive(Parser, Debug)]
#[command(about = "Quality report for a directory of generated episodes")]
struct Args {
  /// directory containing ep-* episode folders (as written by lob-gen)
  data: PathBuf,
  /// where to write the report; defaults to <data>/report
  #[arg(long)]
  out: Option<PathBuf>,
  /// sampling interval for returns, e.g. 500ms, 1s, 5s
  #[arg(long, default_value = "1s")]
  interval: String,
  /// lags for the return and volatility autocorrelations
  #[arg(long, default_value_t = 25)]
  lags: usize,
  /// lags for the order-sign autocorrelation
  #[arg(long, default_value_t = 100)]
  flow_lags: usize,
  #[arg(long)]
  reference: Option<PathBuf>,
}

fn load_parents(dir: &std::path::Path) -> std::collections::HashMap<u32, u64> {
  fs::read_to_string(dir.join("parents.csv"))
    .unwrap_or_default()
    .lines()
    .filter_map(|l| l.split_once(','))
    .filter_map(|(o, p)| Some((o.parse().ok()?, p.parse().ok()?)))
    .collect()
}

fn main() {
  let args = Args::parse();
  let interval_us = parse_interval(&args.interval).unwrap_or_else(|| {
    eprintln!("cannot parse --interval '{}'", args.interval);
    std::process::exit(2)
  });
  let opts = Opts {
    interval_us,
    lags: args.lags,
    flow_lags: args.flow_lags,
  };

  let mut dirs: Vec<PathBuf> = fs::read_dir(&args.data)
    .unwrap_or_else(|e| {
      eprintln!("cannot read {}: {e}", args.data.display());
      std::process::exit(2)
    })
    .filter_map(|e| e.ok().map(|e| e.path()))
    .filter(|p| {
      p.is_dir()
        && p
          .file_name()
          .is_some_and(|n| n.to_string_lossy().starts_with("ep-"))
    })
    .collect();
  dirs.sort();
  if dirs.is_empty() {
    eprintln!("no ep-* folders in {}", args.data.display());
    std::process::exit(2);
  }

  let results: Vec<Result<(EpisodeMetrics, u64), String>> = dirs
    .par_iter()
    .map(|d| match Episode::load(d) {
      Ok(ep) => Ok((compute(&ep, &load_parents(d), &opts), ep.manifest.n_events)),
      Err(e) => Err(format!("{}: {e}", d.display())),
    })
    .collect();

  let (mut eps, mut failed, mut total_events) = (Vec::new(), Vec::new(), 0u64);
  for r in results {
    match r {
      Ok((m, n)) => {
        total_events += n;
        eps.push(m);
      }
      Err(e) => failed.push(e),
    }
  }

  let rep = report::build(
    &eps,
    failed,
    interval_us as f64 * 1e-6,
    args.lags,
    total_events,
  );
  let out = args.out.unwrap_or_else(|| args.data.join("report"));
  fs::create_dir_all(&out).expect("cannot create output directory");
  let real: Option<Vec<EpisodeMetrics>> = args.reference.as_ref().map(|dir| {
    let mut dirs: Vec<PathBuf> = fs::read_dir(dir)
      .unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", dir.display());
        std::process::exit(2)
      })
      .filter_map(|e| e.ok().map(|e| e.path()))
      .filter(|p| {
        p.is_dir()
          && p
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("ep-"))
      })
      .collect();
    dirs.sort();
    dirs
      .par_iter()
      .map(|d| {
        let ep = Episode::load(d).unwrap_or_else(|e| {
          eprintln!("{}: {e}", d.display());
          std::process::exit(2)
        });
        compute(&ep, &load_parents(d), &opts)
      })
      .collect()
  });

  let mut md = report::markdown(&rep);
  md.push_str(&realism::section(&eps, real.as_deref()));
  fs::write(out.join("report.md"), md).unwrap();
  let mut md = report::markdown(&rep);
  md.push_str(&realism::section(&eps, real.as_deref()));
  fs::write(out.join("report.md"), md).unwrap();
  fs::write(
    out.join("report.json"),
    serde_json::to_vec_pretty(&rep).unwrap(),
  )
  .unwrap();
  fs::write(out.join("episodes.csv"), report::csv(&eps)).unwrap();

  println!("{} episodes, {} events", rep.episodes, rep.total_events);
  for m in &rep.models {
    let passed: Vec<String> = m
      .checks
      .iter()
      .map(|c| format!("{} {:.0}%", c.key, c.pass_rate * 100.0))
      .collect();
    println!(
      "\n{} ({} episodes)\n  {}",
      m.model,
      m.episodes,
      passed.join("\n  ")
    );
  }
  println!(
    "\nreplay errors: {}, crossed adds: {}",
    rep.replay_errors, rep.crossed_adds
  );
  println!("wrote {}", out.display());
  if rep.replay_errors > 0.0 || rep.crossed_adds > 0.0 || !rep.failed_loads.is_empty() {
    eprintln!("INTEGRITY PROBLEM: see report.md");
    std::process::exit(1);
  }
}
