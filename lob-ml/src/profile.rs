//! `lob-ml profile`: where does `features::build` spend its time?
//!
//! Timing each part inside the per-event loop would cost as much as the parts themselves (a
//! clock read is about as expensive as a hash lookup), so the parts are switched on one at a
//! time and the whole build is timed each time; a stage's cost is the difference to the stage
//! before. Everything runs on ONE thread; the real loader runs episodes in parallel.

use crate::cache;
use crate::compare::print_table;
use crate::features::{self, Stages};
use lob_data::Episode;
use std::{
  error::Error,
  fs,
  hint::black_box,
  path::{Path, PathBuf},
  time::Instant,
};

const STAGES: [(&str, Stages); 4] = [
  (
    "replay: apply events, count flow",
    Stages {
      ofi: false,
      tracker: false,
      rows: false,
    },
  ),
  (
    "+ order-flow imbalance (top of book per event)",
    Stages {
      ofi: true,
      tracker: false,
      rows: false,
    },
  ),
  (
    "+ order tracker (per-order state)",
    Stages {
      ofi: true,
      tracker: true,
      rows: false,
    },
  ),
  (
    "+ feature rows (depth, z-scores, columns)",
    Stages {
      ofi: true,
      tracker: true,
      rows: true,
    },
  ),
];

/// Cost of each stage in ms: the differences of the cumulative timings. Timing noise can make
/// a later stage look faster than an earlier one; the cumulative series is made non-decreasing
/// first, so no stage gets a negative cost and the costs still add up to the total.
pub fn deltas(cum_ms: &[(&str, f64)]) -> Vec<f64> {
  let mut hi = 0.0f64;
  cum_ms
    .iter()
    .map(|(_, t)| {
      let d = (t - hi).max(0.0);
      hi = hi.max(*t);
      d
    })
    .collect()
}

pub fn stage_rows(cum_ms: &[(&str, f64)], events: u64, steps: u64) -> Vec<Vec<String>> {
  let d = deltas(cum_ms);
  let total = d.iter().sum::<f64>().max(1e-9);
  let last = cum_ms.len().saturating_sub(1);
  cum_ms
    .iter()
    .zip(&d)
    .enumerate()
    .map(|(i, ((name, _), ms))| {
      let unit = if i == last {
        format!("{:.1} us/step", ms * 1e3 / steps.max(1) as f64)
      } else {
        format!("{:.0} ns/event", ms * 1e6 / events.max(1) as f64)
      };
      vec![
        name.to_string(),
        format!("{ms:.1}"),
        format!("{:.0}%", ms / total * 100.0),
        unit,
      ]
    })
    .collect()
}

fn episode_dirs(data: &Path, limit: usize) -> std::io::Result<Vec<PathBuf>> {
  let mut dirs: Vec<PathBuf> = fs::read_dir(data)?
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
  Ok(dirs)
}

fn name_of(d: &Path) -> String {
  d.file_name()
    .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

pub fn run(data: &Path, limit: usize, repeat: usize) -> Result<(), Box<dyn Error>> {
  if cfg!(debug_assertions) {
    eprintln!("warning: this is a debug build, so the timings mean little: use --release");
  }
  let repeat = repeat.max(1);
  let dirs = episode_dirs(data, limit.max(1))?;
  if dirs.is_empty() {
    return Err(format!("no ep-* folders in {}", data.display()).into());
  }
  let t = Instant::now();
  let eps: Vec<(PathBuf, Episode)> = dirs
    .into_iter()
    .map(|d| Episode::load(&d).map(|e| (d, e)))
    .collect::<Result<_, _>>()?;
  println!(
    "loaded {} episodes in {:.1}s",
    eps.len(),
    t.elapsed().as_secs_f64()
  );
  let events: u64 = eps.iter().map(|(_, e)| e.events.len() as u64).sum();
  let steps: u64 = eps
    .iter()
    .map(|(_, e)| (e.manifest.latent_rows as usize).min(e.latents.len() / e.cols()) as u64)
    .sum();

  // cumulative time of each stage over all episodes, best of `repeat` (the first pass warms caches)
  let mut cum: Vec<(&str, f64)> = Vec::new();
  for (name, st) in STAGES {
    let mut best = f64::INFINITY;
    for _ in 0..repeat {
      let t = Instant::now();
      for (d, ep) in &eps {
        black_box(features::build_with(name_of(d), ep, st));
      }
      best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    cum.push((name, best));
  }
  let header: Vec<String> = ["stage", "ms", "share", "cost"]
    .iter()
    .map(|s| s.to_string())
    .collect();
  println!();
  print_table(header, stage_rows(&cum, events, steps), 1);

  let costs = deltas(&cum);
  let total: f64 = costs.iter().sum();
  let (slowest, _) = cum
    .iter()
    .zip(&costs)
    .max_by(|a, b| a.1.total_cmp(b.1))
    .map(|(c, ms)| (c.0, *ms))
    .unwrap_or(("-", 0.0));
  let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
  println!(
    "\n{} episodes, {events} events, {steps} steps, one thread, best of {repeat}: {total:.0} ms in all, {:.2} M events/s, {:.0} ms per episode",
    eps.len(),
    events as f64 / total / 1e3,
    total / eps.len() as f64
  );
  println!("largest stage: {slowest}. The loader runs episodes on up to {threads} threads, so a whole data set takes at most that much less");

  // the cache: what reading a featurised episode back costs, to compare with building it
  let (d0, ep0) = &eps[0];
  let name = name_of(d0);
  let data0 = features::build(name.clone(), ep0);
  let fp = cache::fingerprint(d0, &ep0.manifest)?;
  let tmp = std::env::temp_dir().join(format!("lob-ml-profile-{}", std::process::id()));
  fs::create_dir_all(&tmp)?;
  cache::store(&tmp, &fp, &data0)?;
  let file = tmp.join(cache::CACHE_FILE);
  let mb = fs::metadata(&file)?.len() as f64 / 1e6;
  let (mut read_ms, mut load_ms) = (f64::INFINITY, f64::INFINITY);
  for _ in 0..repeat.max(3) {
    let t = Instant::now();
    black_box(fs::read(&file)?);
    read_ms = read_ms.min(t.elapsed().as_secs_f64() * 1e3);
    let t = Instant::now();
    black_box(cache::load(&tmp, &fp, name.clone()));
    load_ms = load_ms.min(t.elapsed().as_secs_f64() * 1e3);
  }
  let _ = fs::remove_dir_all(&tmp);
  let build_ms = total / eps.len() as f64;
  println!(
    "\ncache file of {name}: {mb:.1} MB; reading it takes {read_ms:.1} ms ({:.0} MB/s) and parsing it into vectors {:.1} ms more; a build takes {build_ms:.0} ms per episode, {:.0}x the cache load",
    mb / (read_ms / 1e3),
    (load_ms - read_ms).max(0.0),
    build_ms / load_ms.max(1e-9)
  );
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn stage_costs_are_differences_and_noise_never_goes_negative() {
    let cum = [("a", 100.0), ("b", 150.0), ("c", 140.0), ("d", 300.0)];
    assert_eq!(deltas(&cum), vec![100.0, 50.0, 0.0, 150.0]);
    let rows = stage_rows(&cum, 1_000_000, 10_000);
    assert_eq!(rows[0], vec!["a", "100.0", "33%", "100 ns/event"]);
    assert_eq!(rows[2][1], "0.0");
    assert_eq!(rows[3], vec!["d", "150.0", "50%", "15.0 us/step"]); // the last stage is per step
    assert!(stage_rows(&[], 0, 0).is_empty());
  }
}
