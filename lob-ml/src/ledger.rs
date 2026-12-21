//! The negatives ledger: a plain-text record of what was tried, what came of it and why, so a
//! dead end is not run twice. One JSON object per line (`LEDGER.jsonl` by default): append-only,
//! easy to diff, and merges cleanly in git. Commit it next to the code.
//!
//! `add` copies the numbers of the runs it rests on (averaged per configuration, see
//! compare.rs) INTO the entry, so the verdict stays checkable after the run folders are
//! deleted. `list` and `show` read it back, `md` prints it as a markdown document.

use crate::compare::{self, Col, Run};
use crate::meta;
use serde::{Deserialize, Serialize};
use std::{
  collections::BTreeMap,
  error::Error,
  fs,
  io::Write,
  path::{Path, PathBuf},
  str::FromStr,
};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
  Negative,
  Positive,
  Inconclusive,
}

impl FromStr for Verdict {
  type Err = String;
  fn from_str(s: &str) -> Result<Self, String> {
    match s.to_lowercase().as_str() {
      "negative" | "neg" => Ok(Self::Negative),
      "positive" | "pos" => Ok(Self::Positive),
      "inconclusive" | "inc" => Ok(Self::Inconclusive),
      _ => Err(format!(
        "unknown verdict '{s}' (negative, positive or inconclusive)"
      )),
    }
  }
}

impl Verdict {
  pub fn name(self) -> &'static str {
    match self {
      Self::Negative => "negative",
      Self::Positive => "positive",
      Self::Inconclusive => "inconclusive",
    }
  }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Stat {
  pub mean: f64,
  /// sample standard deviation over the runs of the configuration (0 for a single run)
  pub sd: f64,
}

/// One configuration's numbers, averaged over the runs (seeds, folds) that share it.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Snapshot {
  pub label: String,
  pub n: usize,
  #[serde(default)]
  pub runs: Vec<String>,
  #[serde(default)]
  pub commits: Vec<String>,
  #[serde(default)]
  pub data_ids: Vec<String>,
  pub metrics: BTreeMap<String, Stat>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Entry {
  pub id: u32,
  /// UTC, YYYY-MM-DD
  pub date: String,
  pub title: String,
  pub verdict: Verdict,
  pub why: String,
  #[serde(default)]
  pub tags: Vec<String>,
  #[serde(default)]
  pub results: Vec<Snapshot>,
}

/// UTC calendar date of a unix time (civil-from-days, Howard Hinnant's algorithm).
pub fn ymd(unix: u64) -> String {
  let z = (unix / 86_400) as i64 + 719_468;
  let era = z.div_euclid(146_097);
  let doe = z.rem_euclid(146_097);
  let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
  let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  let mp = (5 * doy + 2) / 153;
  let d = doy - (153 * mp + 2) / 5 + 1;
  let m = if mp < 10 { mp + 3 } else { mp - 9 };
  let y = yoe + era * 400 + (m <= 2) as i64;
  format!("{y:04}-{m:02}-{d:02}")
}

pub fn stat(v: &[f64]) -> Option<Stat> {
  if v.is_empty() {
    return None;
  }
  let n = v.len() as f64;
  let mean = v.iter().sum::<f64>() / n;
  let sd = if v.len() > 1 {
    (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
  } else {
    0.0
  };
  Some(Stat { mean, sd })
}

/// All entries; a missing file is an empty ledger, a damaged line an error naming it.
pub fn read(file: &Path) -> Result<Vec<Entry>, String> {
  let text = match fs::read_to_string(file) {
    Ok(t) => t,
    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
    Err(e) => return Err(format!("{}: {e}", file.display())),
  };
  text
    .lines()
    .enumerate()
    .filter(|(_, l)| !l.trim().is_empty())
    .map(|(i, l)| {
      serde_json::from_str(l).map_err(|e| format!("{} line {}: {e}", file.display(), i + 1))
    })
    .collect()
}

fn next_id(entries: &[Entry]) -> u32 {
  entries.iter().map(|e| e.id).max().map_or(1, |m| m + 1)
}

fn append(file: &Path, e: &Entry) -> Result<(), Box<dyn Error>> {
  if let Some(dir) = file.parent().filter(|d| !d.as_os_str().is_empty()) {
    fs::create_dir_all(dir)?;
  }
  let mut line = serde_json::to_string(e)?;
  line.push('\n');
  // a hand-edited file may lack its final newline: do not glue the new entry onto that line
  if fs::read(file).is_ok_and(|b| !b.is_empty() && !b.ends_with(b"\n")) {
    line.insert(0, '\n');
  }
  let mut f = fs::OpenOptions::new()
    .create(true)
    .append(true)
    .open(file)?;
  f.write_all(line.as_bytes())?;
  Ok(())
}

fn snapshots(runs: &[Run]) -> Vec<Snapshot> {
  compare::group(runs)
    .into_iter()
    .map(|(label, members)| {
      let mut metrics = BTreeMap::new();
      for c in Col::ALL {
        let v: Vec<f64> = members
          .iter()
          .filter_map(|r| c.get(r))
          .filter(|x| x.is_finite()) // JSON cannot hold NaN
          .collect();
        if let Some(s) = stat(&v) {
          metrics.insert(c.name().to_string(), s);
        }
      }
      let mut commits: Vec<String> = members
        .iter()
        .map(|r| compare::commit_of(r))
        .filter(|c| c != "-")
        .collect();
      commits.sort();
      commits.dedup();
      let mut data_ids: Vec<String> = members
        .iter()
        .map(|r| r.info.meta.data_id.clone())
        .filter(|d| !d.is_empty())
        .collect();
      data_ids.sort();
      data_ids.dedup();
      Snapshot {
        label,
        n: members.len(),
        runs: members.iter().map(|r| r.path.clone()).collect(),
        commits,
        data_ids,
        metrics,
      }
    })
    .collect()
}

pub fn add(
  file: &Path,
  title: &str,
  verdict: Verdict,
  why: &str,
  tags: &[String],
  run_dirs: &[PathBuf],
) -> Result<(), Box<dyn Error>> {
  let (title, why) = (title.trim(), why.trim());
  if title.is_empty() || why.is_empty() {
    return Err("an entry needs a title and a --why: the reason is the point of the ledger".into());
  }
  let entries = read(file)?;
  if let Some(d) = entries.iter().find(|e| e.title.eq_ignore_ascii_case(title)) {
    return Err(
      format!(
        "entry #{} already has this title: give a new attempt a new title (for example '{title} v2')",
        d.id
      )
      .into(),
    );
  }
  let runs = if run_dirs.is_empty() {
    Vec::new()
  } else {
    let r = compare::collect(run_dirs);
    if r.is_empty() {
      return Err("none of the --runs folders contains a saved run".into());
    }
    r
  };
  let mut tags: Vec<String> = tags
    .iter()
    .map(|t| t.trim().to_lowercase())
    .filter(|t| !t.is_empty())
    .collect();
  tags.sort();
  tags.dedup();
  let entry = Entry {
    id: next_id(&entries),
    date: ymd(meta::unix_now()),
    title: title.to_string(),
    verdict,
    why: why.to_string(),
    tags,
    results: snapshots(&runs),
  };
  append(file, &entry)?;
  println!(
    "recorded #{} [{}] in {} with {} configuration(s) of numbers",
    entry.id,
    verdict.name(),
    file.display(),
    entry.results.len()
  );
  if runs.is_empty() {
    println!("note: no --runs given, so no numbers were recorded with it");
  }
  Ok(())
}

fn matches(e: &Entry, verdict: Option<Verdict>, tag: Option<&str>, search: Option<&str>) -> bool {
  if verdict.is_some_and(|v| v != e.verdict) {
    return false;
  }
  if let Some(t) = tag {
    if !e.tags.iter().any(|x| x.eq_ignore_ascii_case(t)) {
      return false;
    }
  }
  if let Some(s) = search {
    let s = s.to_lowercase();
    let in_text = [e.title.as_str(), e.why.as_str()]
      .into_iter()
      .map(str::to_lowercase)
      .chain(e.tags.iter().map(|t| t.to_lowercase()))
      .chain(e.results.iter().map(|r| r.label.to_lowercase()))
      .any(|h| h.contains(&s));
    if !in_text {
      return false;
    }
  }
  true
}

pub fn list(
  file: &Path,
  verdict: Option<Verdict>,
  tag: Option<&str>,
  search: Option<&str>,
) -> Result<(), Box<dyn Error>> {
  let all = read(file)?;
  let shown: Vec<&Entry> = all
    .iter()
    .filter(|e| matches(e, verdict, tag, search))
    .collect();
  if shown.is_empty() {
    if all.is_empty() {
      println!("the ledger {} is empty", file.display());
    } else {
      println!("no entries match ({} in {})", all.len(), file.display());
    }
    return Ok(());
  }
  let header: Vec<String> = ["id", "date", "verdict", "title", "tags", "configs"]
    .iter()
    .map(|s| s.to_string())
    .collect();
  let rows: Vec<Vec<String>> = shown
    .iter()
    .map(|e| {
      vec![
        format!("#{}", e.id),
        e.date.clone(),
        e.verdict.name().to_string(),
        e.title.clone(),
        e.tags.join(","),
        e.results.len().to_string(),
      ]
    })
    .collect();
  compare::print_table(header, rows, 6);
  println!(
    "\n{} of {} entries; `ledger show <id>` prints the reason and the numbers",
    shown.len(),
    all.len()
  );
  Ok(())
}

fn num(v: f64) -> String {
  if v.abs() >= 1000.0 {
    format!("{v:.0}")
  } else {
    format!("{v:.4}")
  }
}

fn cell(s: &Stat, n: usize) -> String {
  if n > 1 {
    format!("{} (sd {})", num(s.mean), num(s.sd))
  } else {
    num(s.mean)
  }
}

pub fn show(file: &Path, id: u32) -> Result<(), Box<dyn Error>> {
  let all = read(file)?;
  let e = all
    .iter()
    .find(|e| e.id == id)
    .ok_or_else(|| format!("no entry #{id} in {}", file.display()))?;
  println!("#{}  [{}]  {}", e.id, e.verdict.name(), e.date);
  println!("{}\n", e.title);
  println!("why: {}", e.why);
  if !e.tags.is_empty() {
    println!("tags: {}", e.tags.join(", "));
  }
  for r in &e.results {
    println!(
      "\n{}  ({} run{})",
      r.label,
      r.n,
      if r.n == 1 { "" } else { "s" }
    );
    for (k, s) in &r.metrics {
      println!("  {k:<8} {}", cell(s, r.n));
    }
    if !r.commits.is_empty() {
      println!(
        "  commits: {}   data: {}",
        r.commits.join(", "),
        r.data_ids.join(", ")
      );
    }
    if !r.runs.is_empty() {
      println!("  runs: {}", r.runs.join(", "));
    }
  }
  Ok(())
}

fn entry_markdown(e: &Entry) -> String {
  let mut s = format!(
    "### #{} [{}] {} ({})\n\n",
    e.id,
    e.verdict.name(),
    e.title,
    e.date
  );
  s += &format!("**Why:** {}\n\n", e.why);
  if !e.tags.is_empty() {
    s += &format!("Tags: {}\n\n", e.tags.join(", "));
  }
  let cols: Vec<&str> = Col::ALL
    .iter()
    .map(|c| c.name())
    .filter(|n| e.results.iter().any(|r| r.metrics.contains_key(*n)))
    .collect();
  if !e.results.is_empty() {
    s += &format!("| configuration | runs | {} |\n", cols.join(" | "));
    s += &format!("|---|---|{}|\n", vec!["---"; cols.len()].join("|"));
    for r in &e.results {
      let cells: Vec<String> = cols
        .iter()
        .map(|c| r.metrics.get(*c).map_or("-".to_string(), |m| cell(m, r.n)))
        .collect();
      s += &format!("| {} | {} | {} |\n", r.label, r.n, cells.join(" | "));
    }
    s += "\n";
  }
  s
}

pub fn markdown(file: &Path) -> Result<(), Box<dyn Error>> {
  let all = read(file)?;
  println!("# Experiment ledger\n");
  let count = |v: Verdict| all.iter().filter(|e| e.verdict == v).count();
  println!(
    "{} entries: {} negative, {} positive, {} inconclusive.\n",
    all.len(),
    count(Verdict::Negative),
    count(Verdict::Positive),
    count(Verdict::Inconclusive)
  );
  for e in &all {
    print!("{}", entry_markdown(e));
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  fn entry(id: u32, title: &str, verdict: Verdict, why: &str, tags: &[&str]) -> Entry {
    Entry {
      id,
      date: "2026-12-21".into(),
      title: title.into(),
      verdict,
      why: why.into(),
      tags: tags.iter().map(|t| t.to_string()).collect(),
      results: vec![Snapshot {
        label: "supervised mamba3 w50 h10".into(),
        n: 5,
        runs: vec![],
        commits: vec![],
        data_ids: vec![],
        metrics: BTreeMap::from([(
          "ic".to_string(),
          Stat {
            mean: 0.0812,
            sd: 0.004,
          },
        )]),
      }],
    }
  }

  #[test]
  fn dates_are_utc_calendar_dates() {
    assert_eq!(ymd(0), "1970-01-01");
    assert_eq!(ymd(951_782_400), "2000-02-29"); // a leap day
    assert_eq!(ymd(1_000_000_000), "2001-09-09");
    assert_eq!(ymd(1_700_000_000), "2023-11-14");
    // 1_700_000_000 is 22:13:20 UTC: 6399 s later is 23:59:59, one more second is the next day
    assert_eq!(ymd(1_700_000_000 + 6_399), "2023-11-14");
    assert_eq!(ymd(1_700_000_000 + 6_400), "2023-11-15");
  }

  #[test]
  fn stat_uses_the_sample_sd_and_handles_one_value_and_none() {
    let s = stat(&[1.0, 2.0, 3.0]).unwrap();
    assert!((s.mean - 2.0).abs() < 1e-12 && (s.sd - 1.0).abs() < 1e-12);
    assert_eq!(stat(&[5.0]), Some(Stat { mean: 5.0, sd: 0.0 }));
    assert_eq!(stat(&[]), None);
  }

  #[test]
  fn entries_append_in_order_and_ids_keep_counting() {
    let file = std::env::temp_dir().join(format!("lob-ml-ledger-{}.jsonl", std::process::id()));
    let _ = fs::remove_file(&file);
    assert!(read(&file).unwrap().is_empty()); // a missing file is an empty ledger
    for i in 1..=3 {
      let id = next_id(&read(&file).unwrap());
      assert_eq!(id, i);
      append(
        &file,
        &entry(id, &format!("idea {i}"), Verdict::Negative, "no gain", &[]),
      )
      .unwrap();
    }
    let all = read(&file).unwrap();
    assert_eq!(all.iter().map(|e| e.id).collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(all[2].results[0].metrics["ic"].mean, 0.0812);

    // a hand-edited file without a final newline keeps its last entry intact
    let text = fs::read_to_string(&file).unwrap();
    fs::write(&file, text.trim_end()).unwrap();
    append(&file, &entry(4, "idea 4", Verdict::Positive, "gain", &[])).unwrap();
    assert_eq!(read(&file).unwrap().len(), 4);

    // a damaged line is reported with its number
    fs::write(
      &file,
      format!("{}\nnot json\n", serde_json::to_string(&all[0]).unwrap()),
    )
    .unwrap();
    let err = read(&file).unwrap_err();
    assert!(err.contains("line 2"), "{err}");
    let _ = fs::remove_file(&file);
  }

  #[test]
  fn filters_search_title_reason_tags_and_configurations() {
    let e = entry(
      1,
      "Mamba-3 MIMO rank 4",
      Verdict::Negative,
      "no gain over rank 1",
      &["ssm", "mamba3"],
    );
    assert!(matches(&e, None, None, None));
    assert!(matches(
      &e,
      Some(Verdict::Negative),
      Some("SSM"),
      Some("rank 1")
    ));
    assert!(!matches(&e, Some(Verdict::Positive), None, None));
    assert!(!matches(&e, None, Some("cnn"), None));
    assert!(matches(&e, None, None, Some("mimo"))); // title, any case
    assert!(matches(&e, None, None, Some("w50"))); // the configuration label
    assert!(!matches(&e, None, None, Some("hawkes")));
  }

  #[test]
  fn verdicts_parse_and_markdown_carries_the_reason_and_numbers() {
    assert_eq!("NEG".parse::<Verdict>().unwrap(), Verdict::Negative);
    assert!("maybe".parse::<Verdict>().is_err());
    let md = entry_markdown(&entry(7, "dead end", Verdict::Negative, "overfits", &["x"]));
    assert!(md.starts_with("### #7 [negative] dead end (2026-12-21)"));
    assert!(md.contains("**Why:** overfits") && md.contains("0.0812 (sd 0.0040)"));
    assert!(md.contains("| configuration | runs | ic |"));
  }
}
