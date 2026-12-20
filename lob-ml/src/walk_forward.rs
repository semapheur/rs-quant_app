//! Walk-forward driver: one child `train` process per fold (the device dtype can only be
//! configured once per process), then a summary across folds.

use crate::multi_seed;
use serde_json::{json, Value};
use std::{collections::BTreeSet, error::Error, fs, path::Path, process::Command};

/// Remove `--name value` or `--name=value` from an argument list.
fn take_option(args: &mut Vec<String>, name: &str) {
  let eq = format!("{name}=");
  let mut i = 0;
  while i < args.len() {
    if args[i] == name {
      args.remove(i);
      if i < args.len() {
        args.remove(i);
      }
      return;
    }
    if args[i].starts_with(&eq) {
      args.remove(i);
      return;
    }
    i += 1;
  }
}

/// Metrics worth reading fold by fold (the full list is in the summary below it).
fn per_fold_key(k: &str) -> bool {
  (k.starts_with("test ") && !k.contains("spread")) || k == "probe test: gain over random"
}

pub fn run_all(folds: usize, out: &Path, init_from: Option<&Path>) -> Result<(), Box<dyn Error>> {
  // the child gets the parent's own arguments, minus the ones set per fold
  let mut base: Vec<String> = std::env::args().skip(1).collect();
  take_option(&mut base, "--out");
  take_option(&mut base, "--init-from");
  let exe = std::env::current_exe()?;

  let mut runs = Vec::new();
  for k in 0..folds {
    let dir = out.join(format!("fold-{k}"));
    println!(
      "\n=== walk-forward fold {} of {folds} -> {} ===",
      k + 1,
      dir.display()
    );
    let mut cmd = Command::new(&exe);
    cmd
      .args(&base)
      .arg("--wf-fold")
      .arg(k.to_string())
      .arg("--out")
      .arg(&dir);
    if let Some(p) = init_from {
      // a pretrained encoder must come from the SAME fold, or it has seen this fold's test data
      cmd.arg("--init-from").arg(p.join(format!("fold-{k}")));
    }
    let status = cmd.status()?;
    if !status.success() {
      return Err(format!("fold {k} failed ({status})").into());
    }
    runs.push(serde_json::from_slice::<Value>(&fs::read(
      dir.join("metrics.json"),
    )?)?);
  }

  let per: Vec<_> = runs.iter().map(multi_seed::scalars).collect();
  let keys: BTreeSet<&String> = per
    .iter()
    .flat_map(|m| m.keys())
    .filter(|k| per_fold_key(k))
    .collect();
  println!("\nper fold (fold 0 = oldest test block):");
  print!("{:<46}", "metric");
  for k in 0..folds {
    print!(" {:>9}", format!("fold {k}"));
  }
  println!();
  for key in keys {
    print!("{key:<46}");
    for m in &per {
      match m.get(key) {
        Some(v) => print!(" {v:>9.4}"),
        None => print!(" {:>9}", "-"),
      }
    }
    println!();
  }

  println!("\nacross {folds} folds (min and max are folds; for accuracy, IC and edge the min is the worst fold):");
  multi_seed::report(
    &runs,
    json!({"walk_forward_folds": folds}),
    &out.join("walk_forward.json"),
  )
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn take_option_handles_both_spellings_and_leaves_the_rest() {
    let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    let mut a = s(&["train", "data", "--out", "runs/x", "--lr", "0.1"]);
    take_option(&mut a, "--out");
    assert_eq!(a, s(&["train", "data", "--lr", "0.1"]));
    let mut b = s(&["train", "--init-from=runs/m", "data"]);
    take_option(&mut b, "--init-from");
    assert_eq!(b, s(&["train", "data"]));
    take_option(&mut b, "--out"); // absent: unchanged
    assert_eq!(b, s(&["train", "data"]));
  }
}
