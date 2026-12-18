//! Aggregate per-episode metrics into a dataset report: JSON for machines,
//! Markdown "dataset card" for people, CSV for plotting.

use crate::metrics::EpisodeMetrics;
use crate::reference::{EXTRAS, REFS};
use lob_proto::ModelKind;
use serde::Serialize;
use std::{
  collections::{BTreeMap, BTreeSet},
  fmt::Write,
};

#[derive(Serialize, Clone, Copy)]
pub struct Dist {
  pub n: usize,
  pub p10: f64,
  pub median: f64,
  pub p90: f64,
}

fn dist(mut v: Vec<f64>) -> Option<Dist> {
  v.retain(|x| x.is_finite());
  if v.is_empty() {
    return None;
  }
  v.sort_by(|a, b| a.total_cmp(b));
  let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
  Some(Dist {
    n: v.len(),
    p10: q(0.1),
    median: q(0.5),
    p90: q(0.9),
  })
}

#[derive(Serialize)]
pub struct CheckAgg {
  pub key: &'static str,
  pub label: &'static str,
  pub note: &'static str,
  pub lo: f64,
  pub hi: f64,
  pub dist: Option<Dist>,
  /// share of episodes where the statistic could be computed
  pub coverage: f64,
  /// share of ALL episodes whose value lies inside [lo, hi] (not computable counts as a miss)
  pub pass_rate: f64,
}

#[derive(Serialize)]
pub struct ModelAgg {
  pub model: String,
  pub episodes: usize,
  pub healthy: usize,
  pub checks: Vec<CheckAgg>,
  pub extras: Vec<(String, Option<Dist>)>,
  pub book_shape: Vec<f64>,
  /// min, median, max of every parameter that varies across the episodes
  pub params: BTreeMap<String, [f64; 3]>,
}

#[derive(Serialize)]
pub struct Report {
  pub interval_s: f64,
  pub lags: usize,
  pub episodes: usize,
  pub failed_loads: Vec<String>,
  pub total_events: u64,
  pub replay_errors: f64,
  pub crossed_adds: f64,
  pub issues: BTreeMap<String, usize>,
  pub models: Vec<ModelAgg>,
}

fn column(eps: &[&EpisodeMetrics], key: &str) -> Vec<f64> {
  eps
    .iter()
    .filter_map(|e| e.scalars.get(key).copied())
    .collect()
}

pub fn build(
  eps: &[EpisodeMetrics],
  failed_loads: Vec<String>,
  interval_s: f64,
  lags: usize,
  total_events: u64,
) -> Report {
  let mut models = Vec::new();
  for kind in ModelKind::ALL {
    let name = kind.info().name;
    let group: Vec<&EpisodeMetrics> = eps.iter().filter(|e| e.model == name).collect();
    if group.is_empty() {
      continue;
    }
    let n = group.len();
    let checks = REFS
      .iter()
      .map(|r| {
        let vals = column(&group, r.key);
        let pass = vals.iter().filter(|v| **v >= r.lo && **v <= r.hi).count();
        CheckAgg {
          key: r.key,
          label: r.label,
          note: r.note,
          lo: r.lo,
          hi: r.hi,
          coverage: vals.len() as f64 / n as f64,
          pass_rate: pass as f64 / n as f64,
          dist: dist(vals),
        }
      })
      .collect();
    let extras = EXTRAS
      .iter()
      .map(|(k, label)| (label.to_string(), dist(column(&group, k))))
      .collect();

    let shapes: Vec<&Vec<f64>> = group
      .iter()
      .map(|e| &e.book_shape)
      .filter(|s| !s.is_empty())
      .collect();
    let book_shape = if shapes.is_empty() {
      vec![]
    } else {
      (0..shapes[0].len())
        .map(|d| shapes.iter().map(|s| s[d]).sum::<f64>() / shapes.len() as f64)
        .collect()
    };

    let keys: BTreeSet<&String> = group.iter().flat_map(|e| e.config.keys()).collect();
    let mut params = BTreeMap::new();
    for k in keys {
      let mut v: Vec<f64> = group
        .iter()
        .filter_map(|e| e.config.get(k).copied())
        .collect();
      v.sort_by(|a, b| a.total_cmp(b));
      if v.len() > 1 && v[0] < v[v.len() - 1] {
        params.insert(k.clone(), [v[0], v[v.len() / 2], v[v.len() - 1]]);
      }
    }

    models.push(ModelAgg {
      model: name.to_string(),
      episodes: n,
      healthy: group.iter().filter(|e| e.generated_ok).count(),
      checks,
      extras,
      book_shape,
      params,
    });
  }

  let mut issues = BTreeMap::new();
  for e in eps {
    for i in &e.issues {
      *issues.entry(i.clone()).or_insert(0) += 1;
    }
  }
  let sum = |k: &str| eps.iter().filter_map(|e| e.scalars.get(k)).sum::<f64>();
  Report {
    interval_s,
    lags,
    episodes: eps.len(),
    failed_loads,
    total_events,
    replay_errors: sum("replay_errors"),
    crossed_adds: sum("crossed_adds"),
    issues,
    models,
  }
}

fn num(v: f64) -> String {
  if v.is_infinite() {
    return if v > 0.0 { "inf".into() } else { "-inf".into() };
  }
  let a = v.abs();
  if a >= 1000.0 {
    format!("{v:.0}")
  } else if a >= 10.0 {
    format!("{v:.1}")
  } else if a >= 1.0 {
    format!("{v:.2}")
  } else {
    format!("{v:.3}")
  }
}

fn dist_cell(d: &Option<Dist>) -> String {
  match d {
    Some(d) => format!("{} [{}, {}]", num(d.median), num(d.p10), num(d.p90)),
    None => "n/a".into(),
  }
}

fn target(lo: f64, hi: f64) -> String {
  match (lo.is_finite(), hi.is_finite()) {
    (true, true) => format!("{} to {}", num(lo), num(hi)),
    (true, false) => format!(">= {}", num(lo)),
    (false, true) => format!("<= {}", num(hi)),
    _ => "any".into(),
  }
}

pub fn markdown(r: &Report) -> String {
  let mut s = String::new();
  let _ = writeln!(s, "# Synthetic L3 dataset report\n");
  let _ = writeln!(
    s,
    "Statistics are computed on the recorded window after each episode's warm-up, with returns sampled every {} s and autocorrelations over {} lags. Cells show `median [10th, 90th percentile]` across episodes.\n",
    num(r.interval_s),
    r.lags
  );

  let _ = writeln!(s, "## Overview\n");
  let _ = writeln!(s, "- Episodes: {}", r.episodes);
  for m in &r.models {
    let _ = writeln!(
      s,
      "  - {}: {} ({} passed the generator's health check)",
      m.model, m.episodes, m.healthy
    );
  }
  let _ = writeln!(
    s,
    "- Events: {} (about {:.0} MB on disk)",
    r.total_events,
    r.total_events as f64 * 32.0 / 1e6
  );
  if !r.failed_loads.is_empty() {
    let _ = writeln!(
      s,
      "- Episodes that could not be loaded: {}",
      r.failed_loads.join(", ")
    );
  }

  let _ = writeln!(s, "\n## Integrity\n");
  let ok = r.replay_errors == 0.0 && r.crossed_adds == 0.0;
  let _ = writeln!(
    s,
    "Replaying every event log into a fresh book: {} inconsistent events, {} crossed-book adds. **{}**",
    r.replay_errors,
    r.crossed_adds,
    if ok { "OK" } else { "PROBLEM: the logs do not describe a valid book; do not train on this data" }
  );
  if !r.issues.is_empty() {
    let _ = writeln!(s, "\nGenerator health flags (count of episodes):\n");
    for (i, n) in &r.issues {
      let _ = writeln!(s, "- {i}: {n}");
    }
  }

  for m in &r.models {
    let _ = writeln!(s, "\n## {} ({} episodes)\n", m.model, m.episodes);
    let _ = writeln!(s, "### Stylized facts\n");
    let _ = writeln!(s, "| Fact | Value | Reference | In range | Computable |");
    let _ = writeln!(s, "|---|---|---|---|---|");
    for c in &m.checks {
      let _ = writeln!(
        s,
        "| {} | {} | {} | {:.0}% | {:.0}% |",
        c.label,
        dist_cell(&c.dist),
        target(c.lo, c.hi),
        c.pass_rate * 100.0,
        c.coverage * 100.0
      );
    }
    let _ = writeln!(s, "\nReference ranges are heuristic bands from the microstructure literature, not calibrated targets.\n");

    let _ = writeln!(s, "### Other measurements\n");
    let _ = writeln!(s, "| Measurement | Value |");
    let _ = writeln!(s, "|---|---|");
    for (label, d) in &m.extras {
      let _ = writeln!(s, "| {} | {} |", label, dist_cell(d));
    }

    if !m.book_shape.is_empty() {
      let _ = writeln!(s, "\n### Average book shape\n\nResting quantity by distance from the best price (ticks):\n\n```");
      let peak = m.book_shape.iter().copied().fold(0.0, f64::max).max(1e-12);
      for (d, v) in m.book_shape.iter().enumerate().take(12) {
        let _ = writeln!(
          s,
          "{d:>3} {:<30} {}",
          "#".repeat((v / peak * 30.0).round() as usize),
          num(*v)
        );
      }
      let _ = writeln!(s, "```");
    }

    if !m.params.is_empty() {
      let _ = writeln!(s, "\n### Parameter coverage\n\nParameters that varied across episodes (min / median / max):\n");
      let _ = writeln!(s, "| Parameter | Min | Median | Max |");
      let _ = writeln!(s, "|---|---|---|---|");
      for (k, [lo, mid, hi]) in &m.params {
        let _ = writeln!(s, "| {k} | {} | {} | {} |", num(*lo), num(*mid), num(*hi));
      }
    }
  }

  let _ = writeln!(
    s,
    "\n## Not checked yet\n\n- Intraday seasonality: needs episodes at least one session long (the time-of-day period is 3600 s by default).\n- Hidden liquidity, latency and queue-position effects: not simulated yet.\n- Agreement with real markets: the reference ranges above are generic. Recalibrate them on real L3 data when it is available."
  );
  s
}

pub fn csv(eps: &[EpisodeMetrics]) -> String {
  let scalar_keys: BTreeSet<&String> = eps.iter().flat_map(|e| e.scalars.keys()).collect();
  let cfg_keys: BTreeSet<&String> = eps.iter().flat_map(|e| e.config.keys()).collect();
  let mut s = String::from("episode,model,seed,generated_ok");
  for k in &scalar_keys {
    let _ = write!(s, ",{k}");
  }
  for k in &cfg_keys {
    let _ = write!(s, ",cfg_{k}");
  }
  s.push('\n');
  for e in eps {
    let _ = write!(
      s,
      "{},\"{}\",{},{}",
      e.episode, e.model, e.seed, e.generated_ok
    );
    for k in &scalar_keys {
      match e.scalars.get(*k) {
        Some(v) => {
          let _ = write!(s, ",{v}");
        }
        None => s.push(','),
      }
    }
    for k in &cfg_keys {
      match e.config.get(*k) {
        Some(v) => {
          let _ = write!(s, ",{v}");
        }
        None => s.push(','),
      }
    }
    s.push('\n');
  }
  s
}
