//! Run the same training with several seeds and report mean and spread per metric.
//! One child process per seed: the device dtype can only be configured once per process.

use serde_json::{json, Value};
use std::{collections::BTreeMap, error::Error, fs, path::Path, process::Command};

pub fn run(seeds: &[u64], out: &Path, rest: &[String]) -> Result<(), Box<dyn Error>> {
  let has = |n: &str| {
    rest
      .iter()
      .any(|a| a == n || a.starts_with(&format!("{n}=")))
  };
  if has("--walk-forward") && !has("--wf-fold") {
    return Err(
      "`seeds` with --walk-forward needs --wf-fold N: it then measures seed noise on that one fold"
        .into(),
    );
  }
  if seeds.len() < 2 {
    return Err("--seeds needs at least two seeds".into());
  }
  for a in rest {
    if a == "--seed" || a.starts_with("--seed=") || a == "--out" || a.starts_with("--out=") {
      return Err(format!("{a} is set by `seeds`: pass --seeds and --out to it instead").into());
    }
  }
  let exe = std::env::current_exe()?;
  let mut runs = Vec::new();
  for &s in seeds {
    let dir = out.join(format!("seed-{s}"));
    println!("\n=== seed {s} -> {} ===", dir.display());
    let status = Command::new(&exe)
      .arg("train")
      .args(rest)
      .arg("--seed")
      .arg(s.to_string())
      .arg("--out")
      .arg(&dir)
      .status()?;
    if !status.success() {
      return Err(format!("the run for seed {s} failed ({status})").into());
    }
    runs.push(serde_json::from_slice::<Value>(&fs::read(
      dir.join("metrics.json"),
    )?)?);
  }

  println!("\n{} seeds {:?}", seeds.len(), seeds);
  if !rest
    .iter()
    .any(|a| a == "--split-seed" || a.starts_with("--split-seed="))
  {
    println!("note: the split changes with the seed, so the spread mixes split and init noise (fix it with --split-seed)");
  }
  report(&runs, json!({"seeds": seeds}), &out.join("summary.json"))
}

/// Mean, spread and range of every scalar metric across runs (seeds or folds).
pub(crate) fn report(runs: &[Value], info: Value, file: &Path) -> Result<(), Box<dyn Error>> {
  let mut by: BTreeMap<String, Vec<f64>> = BTreeMap::new();
  for r in runs {
    for (k, v) in scalars(r) {
      by.entry(k).or_default().push(v);
    }
  }
  println!(
    "{:<46} {:>3} {:>9} {:>9} {:>9} {:>9}",
    "metric", "n", "mean", "sd", "min", "max"
  );
  let mut summary = serde_json::Map::new();
  for (k, v) in &by {
    let (mean, sd, min, max) = stats(v);
    println!(
      "{k:<46} {:>3} {mean:>9.4} {sd:>9.4} {min:>9.4} {max:>9.4}",
      v.len()
    );
    summary.insert(
      k.clone(),
      json!({"n": v.len(), "mean": mean, "sd": sd, "min": min, "max": max, "values": v}),
    );
  }
  let mut doc = serde_json::Map::new();
  if let Value::Object(m) = info {
    doc.extend(m);
  }
  doc.insert("metrics".into(), Value::Object(summary));
  fs::write(file, serde_json::to_vec_pretty(&Value::Object(doc))?)?;
  println!("\nwrote {}", file.display());
  Ok(())
}

fn put(out: &mut BTreeMap<String, f64>, k: String, v: Option<f64>) {
  if let Some(v) = v.filter(|v| v.is_finite()) {
    out.insert(k, v);
  }
}

/// The scalar metrics of one run, read from its metrics.json (either objective).
pub(crate) fn scalars(m: &Value) -> BTreeMap<String, f64> {
  let mut o = BTreeMap::new();
  for part in ["validation", "test"] {
    let e = &m[part];
    put(&mut o, format!("{part} accuracy"), e["accuracy"].as_f64());
    put(&mut o, format!("{part} move corr"), e["move_corr"].as_f64());
    if let Some(ics) = e["ic"].as_array() {
      for (i, ic) in ics.iter().enumerate() {
        let h = e["horizons"][i].as_u64().unwrap_or(i as u64);
        put(&mut o, format!("{part} IC@{h}"), ic["ic"].as_f64());
      }
    }
    put(
      &mut o,
      format!("{part} mean spread"),
      e["mean_spread_ticks"].as_f64(),
    );
    if let Some(edges) = e["edge"].as_array() {
      for (i, x) in edges.iter().enumerate() {
        if x["n"].as_u64().unwrap_or(0) > 0 {
          let h = e["horizons"][i].as_u64().unwrap_or(i as u64);
          put(&mut o, format!("{part} edge@{h}"), x["edge"].as_f64());
        }
      }
    }
  }
  put(
    &mut o,
    "validation masked loss".into(),
    m["validation_masked_loss"].as_f64(),
  );
  put(
    &mut o,
    "test masked loss".into(),
    m["test_masked_loss"].as_f64(),
  );
  for part in ["validation", "test"] {
    let k = format!("{part}_jepa_loss");
    put(&mut o, format!("{part} jepa loss"), m[k.as_str()].as_f64());
  }
  put(
    &mut o,
    "test bits/event".into(),
    m["test_event"]["bits_per_event"].as_f64(),
  );
  if let Some(rows) = m["suite"]["direction"].as_array() {
    for r in rows {
      let set = r["eval_set"].as_str().unwrap_or("?");
      let (e, rnd, raw) = (
        r["acc_encoder"].as_f64(),
        r["acc_random"].as_f64(),
        r["acc_raw"].as_f64(),
      );
      put(&mut o, format!("probe {set}: encoder acc"), e);
      put(
        &mut o,
        format!("probe {set}: gain over random"),
        e.zip(rnd).map(|(a, b)| a - b),
      );
      put(
        &mut o,
        format!("probe {set}: gain over raw"),
        e.zip(raw).map(|(a, b)| a - b),
      );
      put(
        &mut o,
        format!("probe {set}: shuffled control"),
        r["acc_shuffled"].as_f64(),
      );
      put(
        &mut o,
        format!("probe {set}: rotated control"),
        r["acc_rotated"].as_f64(),
      );
    }
  }
  if let Some(rows) = m["suite"]["latents"].as_array() {
    let gains: Vec<f64> = rows
      .iter()
      .filter_map(|r| Some(r["r2_encoder"].as_f64()? - r["r2_random"].as_f64()?))
      .collect();
    if !gains.is_empty() {
      put(
        &mut o,
        "latent R2: mean gain over random".into(),
        Some(gains.iter().sum::<f64>() / gains.len() as f64),
      );
    }
  }
  o
}

/// (mean, sample sd, min, max)
fn stats(v: &[f64]) -> (f64, f64, f64, f64) {
  let n = v.len() as f64;
  let mean = v.iter().sum::<f64>() / n;
  let sd = if v.len() > 1 {
    (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
  } else {
    0.0
  };
  let min = v.iter().copied().fold(f64::INFINITY, f64::min);
  let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
  (mean, sd, min, max)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn stats_use_the_sample_sd() {
    let (m, sd, lo, hi) = stats(&[1.0, 2.0, 3.0]);
    assert!((m - 2.0).abs() < 1e-12 && (sd - 1.0).abs() < 1e-12 && lo == 1.0 && hi == 3.0);
  }

  #[test]
  fn scalars_read_both_objectives_and_skip_null() {
    let m = json!({
      "test": {"accuracy": 0.5, "horizons": [10], "ic": [{"ic": 0.1}]},
      "test_masked_loss": 0.8,
      "suite": {"direction": [{"eval_set": "test", "acc_encoder": 0.5, "acc_random": 0.4, "acc_raw": null, "acc_shuffled": 0.34, "acc_rotated": 0.35}]}
    });
    let s = scalars(&m);
    assert_eq!(s["test IC@10"], 0.1);
    assert_eq!(s["test masked loss"], 0.8);
    assert!((s["probe test: gain over random"] - 0.1).abs() < 1e-12);
    assert!(!s.contains_key("probe test: gain over raw")); // NaN is stored as null
    assert_eq!(s["probe test: rotated control"], 0.35);
  }
}
