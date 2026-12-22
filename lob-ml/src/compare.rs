//! `lob-ml compare`: read saved runs and print them in one table.
//!
//! Runs that differ only in seed, fold or output folder are one CONFIGURATION: they share the
//! objective, architecture, window, horizons, labels, precision, ablation, fine-tuning setup
//! and feature version. The table averages each configuration over its runs and shows the
//! spread (sd) when there is more than one.

use crate::arch;
use crate::dataset::Norm;
use crate::features;
use crate::multi_seed::scalars;
use crate::train::RunInfo;
use serde_json::Value;
use std::{
  collections::BTreeMap,
  error::Error,
  fs,
  path::{Path, PathBuf},
};

#[derive(Clone, Copy)]
pub(crate) enum Col {
  Params,
  Acc,
  Ic,
  Edge,
  Mask,
  Bits,
  Probe,
  Latent,
  Time,
}

pub(crate) struct Run {
  pub(crate) path: String,
  pub(crate) info: RunInfo,
  pub(crate) metrics: Value,
  pub(crate) sc: BTreeMap<String, f64>,
}

impl Col {
  pub(crate) const ALL: [Col; 9] = [
    Col::Params,
    Col::Acc,
    Col::Ic,
    Col::Edge,
    Col::Mask,
    Col::Bits,
    Col::Probe,
    Col::Latent,
    Col::Time,
  ];
  pub(crate) fn name(self) -> &'static str {
    match self {
      Col::Params => "params",
      Col::Acc => "acc",
      Col::Ic => "ic",
      Col::Edge => "edge",
      Col::Mask => "mask",
      Col::Bits => "bits",
      Col::Probe => "probe",
      Col::Latent => "latent",
      Col::Time => "time",
    }
  }

  fn parse(s: &str) -> Option<Col> {
    Col::ALL.into_iter().find(|c| c.name() == s)
  }

  /// smaller is better (for --sort)
  fn lower_is_better(self) -> bool {
    matches!(self, Col::Params | Col::Mask | Col::Bits | Col::Time)
  }

  fn signed(self) -> bool {
    matches!(self, Col::Ic | Col::Edge | Col::Probe | Col::Latent)
  }

  pub(crate) fn get(self, r: &Run) -> Option<f64> {
    let h = r.info.horizon;
    let find = |prefix: &str, suffix: &str| {
      r.sc
        .iter()
        .find(|(k, _)| k.starts_with(prefix) && k.ends_with(suffix))
        .map(|(_, v)| *v)
    };
    match self {
      Col::Params => r.metrics["parameters"].as_f64(),
      Col::Acc => r.sc.get("test accuracy").copied(),
      Col::Ic => r.sc.get(&format!("test IC@{h}")).copied(),
      Col::Edge => r.sc.get(&format!("test edge@{h}")).copied(),
      Col::Mask => r.sc.get("test masked loss").copied(),
      Col::Bits => r.sc.get("test bits/event").copied(),
      Col::Probe => find("probe test", ": gain over random"),
      Col::Latent => r.sc.get("latent R2: mean gain over random").copied(),
      Col::Time => r.metrics["train_seconds"].as_f64(),
    }
  }
}

fn human(v: f64) -> String {
  if v >= 1e6 {
    format!("{:.1}M", v / 1e6)
  } else if v >= 1e3 {
    format!("{:.0}k", v / 1e3)
  } else {
    format!("{v:.0}")
  }
}

/// One table cell: the mean, and "(sd ..)" when several runs went into it.
fn cell(col: Col, v: &[f64]) -> String {
  if v.is_empty() {
    return "-".into();
  }
  let n = v.len() as f64;
  let mean = v.iter().sum::<f64>() / n;
  match col {
    Col::Params => return human(mean),
    Col::Time => return format!("{mean:.0}s"),
    _ => {}
  }
  let m = if col.signed() {
    format!("{mean:+.3}")
  } else {
    format!("{mean:.3}")
  };
  if v.len() > 1 {
    let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    format!("{m} (sd {sd:.3})")
  } else {
    m
  }
}

/// Which feature groups were switched off, read back from the saved normalisation (an
/// ablated column has std 1e30; see `Dataset::fit_norm`).
fn ablation(norm: &Norm) -> String {
  let off = |r: std::ops::Range<usize>| {
    r.clone()
      .all(|f| norm.std.get(f).is_some_and(|s| *s >= 1e29))
  };
  let mut v = Vec::new();
  if off(features::FLOW_START..features::REL_START) {
    v.push("flow");
  }
  if off(features::REL_START..features::ORDER_START) {
    v.push("relative");
  }
  if off(features::ORDER_START..features::N_FEATURES) {
    v.push("order");
  }
  v.join("+")
}

/// (grouping key, short label) of a run's configuration.
pub(crate) fn config(r: &Run) -> (String, String) {
  let i = &r.info;
  let abl = ablation(&i.norm);
  let tuned = r.metrics["init_from"]
    .as_str()
    .map(|_| format!("ft{}", r.metrics["freeze_steps"].as_u64().unwrap_or(0)));
  let preset_like = arch::preset(&i.net.arch.name).is_some_and(|p| p == i.net.arch);

  let mut label = format!(
    "{} {}{} w{} h{}",
    i.objective,
    i.net.arch.name,
    if preset_like { "" } else { "*" }, // * = a preset with changed settings, or a custom file
    i.window,
    i.horizon
  );
  if !i.aux_horizons.is_empty() {
    let h: Vec<String> = i.aux_horizons.iter().map(|x| x.to_string()).collect();
    label += &format!(" aux{}", h.join(","));
  }
  if let Some(h) = &i.holdout {
    label += &format!(" no-{h}");
  }
  if let Some(t) = &tuned {
    label += &format!(" {t}");
  }
  if !abl.is_empty() {
    label += &format!(" -{abl}");
  }
  if i.precision != crate::precision::Precision::F32 {
    label += &format!(" {}", i.precision.name());
  }
  if i.net.channels != 64 || i.net.embed != 64 {
    label += &format!(" c{}e{}", i.net.channels, i.net.embed);
  }

  let hyper = serde_json::to_string(&i.hyper).unwrap_or_default();
  if let Some(h) = &i.hyper {
    let mut fp = crate::meta::Fnv::new();
    fp.bytes(hyper.as_bytes());
    label += &format!(" s{} lr{:e} #{}", h.steps, h.lr, &fp.hex()[..4]);
  }

  let key = [
    i.objective.clone(),
    serde_json::to_string(&i.net.arch).unwrap_or_default(),
    i.net.channels.to_string(),
    i.net.embed.to_string(),
    i.window.to_string(),
    i.horizon.to_string(),
    format!("{:?}", i.aux_horizons),
    i.flat_frac.to_string(),
    format!("{:?}", i.holdout),
    i.precision.name().to_string(),
    abl,
    tuned.unwrap_or_default(),
    i.meta.feature_version.to_string(),
    i.eval_episodes.to_string(),
    hyper,
  ]
  .join("|");
  (key, label)
}

pub(crate) fn commit_of(r: &Run) -> String {
  match &r.info.meta.git_commit {
    Some(c) => format!(
      "{}{}",
      &c[..c.len().min(7)],
      if r.info.meta.git_dirty == Some(true) {
        "*"
      } else {
        ""
      }
    ),
    None => "-".into(),
  }
}

fn find_runs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
  if dir.join("run.json").is_file() && dir.join("metrics.json").is_file() {
    out.push(dir.to_path_buf());
    return;
  }
  if depth == 0 {
    return;
  }
  let Ok(rd) = fs::read_dir(dir) else { return };
  let mut subs: Vec<PathBuf> = rd
    .filter_map(|e| e.ok().map(|e| e.path()))
    .filter(|p| {
      p.is_dir()
        && !p
          .file_name()
          .is_some_and(|n| n.to_string_lossy().starts_with('.'))
    })
    .collect();
  subs.sort();
  for s in subs {
    find_runs(&s, depth - 1, out);
  }
}

fn load(root: &Path, dir: &Path) -> Result<Run, String> {
  let read = |name: &str| fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"));
  let info: RunInfo =
    serde_json::from_slice(&read("run.json")?).map_err(|e| format!("run.json: {e}"))?;
  let metrics: Value =
    serde_json::from_slice(&read("metrics.json")?).map_err(|e| format!("metrics.json: {e}"))?;
  let rel = dir.strip_prefix(root).unwrap_or(dir);
  let shown = match root.file_name() {
    Some(n) => PathBuf::from(n).join(rel),
    None => rel.to_path_buf(),
  };
  Ok(Run {
    path: shown.display().to_string(),
    sc: scalars(&metrics),
    info,
    metrics,
  })
}

pub(crate) fn print_table(header: Vec<String>, rows: Vec<Vec<String>>, left: usize) {
  let width = |c: usize| {
    rows
      .iter()
      .map(|r| r[c].chars().count())
      .chain([header[c].chars().count()])
      .max()
      .unwrap_or(0)
  };
  let widths: Vec<usize> = (0..header.len()).map(width).collect();
  let line = |r: &[String]| {
    let cells: Vec<String> = r
      .iter()
      .enumerate()
      .map(|(c, s)| {
        let pad = widths[c] - s.chars().count();
        if c < left {
          format!("{s}{}", " ".repeat(pad))
        } else {
          format!("{}{s}", " ".repeat(pad))
        }
      })
      .collect();
    println!("{}", cells.join("  "));
  };
  line(&header);
  for r in &rows {
    line(r);
  }
}

/// Find and load every run under the given folders; problems are reported and skipped.
pub(crate) fn collect(dirs: &[PathBuf]) -> Vec<Run> {
  let mut runs = Vec::new();
  for root in dirs {
    let mut found = Vec::new();
    find_runs(root, 4, &mut found);
    if found.is_empty() {
      eprintln!("no runs found under {}", root.display());
    }
    for p in found {
      match load(root, &p) {
        Ok(r) => runs.push(r),
        Err(e) => eprintln!("skipped {}: {e}", p.display()),
      }
    }
  }
  runs
}

/// Runs of one configuration together, sorted by label: (label, runs).
pub(crate) fn group(runs: &[Run]) -> Vec<(String, Vec<&Run>)> {
  let mut groups: BTreeMap<String, (String, Vec<&Run>)> = BTreeMap::new();
  for r in runs {
    let (key, label) = config(r);
    groups
      .entry(key)
      .or_insert_with(|| (label, Vec::new()))
      .1
      .push(r);
  }
  let mut v: Vec<(String, Vec<&Run>)> = groups.into_values().collect();
  v.sort_by(|a, b| a.0.cmp(&b.0));
  v
}

pub fn run(
  dirs: &[PathBuf],
  per_run: bool,
  sort: Option<&str>,
  objective: Option<&str>,
) -> Result<(), Box<dyn Error>> {
  let sort_col = match sort {
    Some(s) => Some(Col::parse(s).ok_or_else(|| {
      format!("unknown --sort '{s}' (acc, ic, edge, mask, bits, probe, latent, params or time)")
    })?),
    None => None,
  };
  let mut runs = collect(dirs);
  if let Some(o) = objective {
    runs.retain(|r| r.info.objective == o);
  }
  if runs.is_empty() {
    return Err("no runs to compare".into());
  }

  let cols: Vec<String> = Col::ALL.iter().map(|c| c.name().to_string()).collect();
  if per_run {
    let mut order: Vec<&Run> = runs.iter().collect();
    if let Some(c) = sort_col {
      order.sort_by(|a, b| rank(c, c.get(a), c.get(b)));
    }
    let mut header = vec!["run".to_string(), "commit".into(), "data".into()];
    header.extend(cols);
    let rows = order
      .iter()
      .map(|r| {
        let mut row = vec![
          r.path.clone(),
          commit_of(r),
          r.info.meta.data_id.chars().take(8).collect::<String>(),
        ];
        row.extend(
          Col::ALL
            .iter()
            .map(|c| cell(*c, &c.get(r).into_iter().collect::<Vec<_>>())),
        );
        row
      })
      .collect();
    print_table(header, rows, 3);
    return Ok(());
  }

  let mut groups = group(&runs);
  if let Some(c) = sort_col {
    let mean = |g: &(String, Vec<&Run>)| {
      let v: Vec<f64> = g.1.iter().filter_map(|r| c.get(r)).collect();
      (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    };
    groups.sort_by(|a, b| rank(c, mean(a), mean(b)));
  }

  let mut header = vec!["configuration".to_string(), "n".into()];
  header.extend(cols);
  let rows = groups
    .iter()
    .map(|(label, members)| {
      let mut row = vec![label.clone(), members.len().to_string()];
      row.extend(Col::ALL.iter().map(|c| {
        cell(
          *c,
          &members.iter().filter_map(|r| c.get(r)).collect::<Vec<_>>(),
        )
      }));
      row
    })
    .collect();
  print_table(header, rows, 1);
  println!(
    "\n{} runs in {} configurations; n = runs averaged (seeds or folds). ic, edge, acc: higher is better; mask: lower; probe and latent: gain over an untrained encoder",
    runs.len(),
    groups.len()
  );
  for (label, members) in &groups {
    let mut commits: Vec<String> = members
      .iter()
      .map(|r| commit_of(r))
      .filter(|c| c != "-")
      .collect();
    commits.sort();
    commits.dedup();
    if commits.len() > 1 {
      println!(
        "warning: '{label}' mixes runs from different commits: {}",
        commits.join(", ")
      );
    }
  }
  Ok(())
}

/// Best first; runs without the metric last.
fn rank(c: Col, a: Option<f64>, b: Option<f64>) -> std::cmp::Ordering {
  match (a, b) {
    (Some(x), Some(y)) => {
      if c.lower_is_better() {
        x.total_cmp(&y)
      } else {
        y.total_cmp(&x)
      }
    }
    (Some(_), None) => std::cmp::Ordering::Less,
    (None, Some(_)) => std::cmp::Ordering::Greater,
    (None, None) => std::cmp::Ordering::Equal,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn run(seed: u64, window: usize, ablated: std::ops::Range<usize>) -> Run {
    let n = features::N_FEATURES;
    let mut std = vec![1.0f64; n];
    for f in ablated {
      std[f] = 1e30;
    }
    let info: RunInfo = serde_json::from_value(serde_json::json!({
      "objective": "supervised",
      "net": {"features": n, "channels": 64, "embed": 64},
      "window": window, "horizon": 10, "flat_frac": 0.34, "include_flagged": false,
      "norm": {"mean": vec![0.0f64; n], "std": std},
      "labels": {"theta": 1.0, "delta_std": 1.0},
      "train": [], "val": [], "test": [], "seed": seed
    }))
    .unwrap(); // no "meta": a run saved before provenance existed
    let metrics = serde_json::json!({
      "parameters": 1000.0,
      "test": {"accuracy": 0.5, "horizons": [10], "ic": [{"ic": 0.1}]}
    });
    Run {
      path: "r".into(),
      sc: scalars(&metrics),
      info,
      metrics,
    }
  }

  #[test]
  fn seeds_share_a_configuration_but_windows_and_ablations_do_not() {
    let none = 0..0;
    assert_eq!(
      config(&run(1, 50, none.clone())).0,
      config(&run(2, 50, none.clone())).0
    );
    assert_ne!(
      config(&run(1, 50, none.clone())).0,
      config(&run(1, 100, none.clone())).0
    );
    let flow = features::FLOW_START..features::REL_START;
    let (key, label) = config(&run(1, 50, flow));
    assert!(label.ends_with("-flow"), "{label}");
    assert_ne!(key, config(&run(1, 50, none)).0);
  }

  #[test]
  fn columns_read_the_primary_horizon_and_cells_show_the_spread() {
    let r = run(1, 50, 0..0);
    assert_eq!(Col::Ic.get(&r), Some(0.1));
    assert_eq!(Col::Acc.get(&r), Some(0.5));
    assert_eq!(Col::Params.get(&r), Some(1000.0));
    assert_eq!(Col::Edge.get(&r), None); // not in this run
    assert_eq!(cell(Col::Ic, &[0.1]), "+0.100");
    assert_eq!(cell(Col::Ic, &[0.1, 0.3]), "+0.200 (sd 0.141)");
    assert_eq!(cell(Col::Params, &[1_234_000.0]), "1.2M");
    assert_eq!(cell(Col::Mask, &[]), "-");
  }

  #[test]
  fn sorting_puts_the_best_first_and_missing_last() {
    use std::cmp::Ordering::*;
    assert_eq!(rank(Col::Ic, Some(0.2), Some(0.1)), Less);
    assert_eq!(rank(Col::Mask, Some(0.2), Some(0.1)), Greater); // lower is better
    assert_eq!(rank(Col::Ic, None, Some(0.1)), Greater);
  }
}
