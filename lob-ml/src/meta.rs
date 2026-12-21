//! Provenance stored in run.json: which code, which data and which command produced a run.
//! The git state and the command line are captured when the run STARTS (`init`), so editing
//! files during a long run does not change what is recorded.

use crate::{cache, features, orders};
use serde::{Deserialize, Serialize};
use std::{
  process::Command,
  sync::OnceLock,
  time::{SystemTime, UNIX_EPOCH},
};

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct RunMeta {
  pub lob_ml_version: String,
  /// HEAD when the run started (None outside a git checkout or without git)
  pub git_commit: Option<String>,
  /// tracked files changed since that commit (untracked files are ignored on purpose:
  /// runs/ and data/ are untracked output folders)
  pub git_dirty: Option<bool>,
  pub started_unix: u64,
  pub finished_unix: u64,
  /// the command line, without the program name
  pub args: Vec<String>,
  /// 0 in runs saved before this field existed
  pub feature_version: u32,
  pub n_features: usize,
  /// hash of the episodes the run used (names, seeds, sizes); see `Dataset::data_id`
  pub data_id: String,
  pub episodes: usize,
  /// the order tracker's reading of TRADE records (orders.rs): changes the order features
  pub trade_resting_in_aux: bool,
}

struct Start {
  git_commit: Option<String>,
  git_dirty: Option<bool>,
  started_unix: u64,
  args: Vec<String>,
}

static START: OnceLock<Start> = OnceLock::new();

pub fn unix_now() -> u64 {
  SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0, |d| d.as_secs())
}

fn git(args: &[&str]) -> Option<String> {
  let out = Command::new("git").args(args).output().ok()?;
  out
    .status
    .success()
    .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

impl Start {
  fn capture() -> Self {
    Self {
      git_commit: git(&["rev-parse", "HEAD"]).filter(|c| !c.is_empty()),
      git_dirty: git(&["status", "--porcelain", "--untracked-files=no"]).map(|s| !s.is_empty()),
      started_unix: unix_now(),
      args: std::env::args().skip(1).collect(),
    }
  }
}

/// Call once at the start of a run.
pub fn init() {
  START.get_or_init(Start::capture);
}

impl RunMeta {
  pub fn collect(data_id: String, episodes: usize) -> Self {
    let s = START.get_or_init(Start::capture);
    Self {
      lob_ml_version: env!("CARGO_PKG_VERSION").into(),
      git_commit: s.git_commit.clone(),
      git_dirty: s.git_dirty,
      started_unix: s.started_unix,
      finished_unix: unix_now(),
      args: s.args.clone(),
      feature_version: cache::FEATURE_VERSION,
      n_features: features::N_FEATURES,
      data_id,
      episodes,
      trade_resting_in_aux: orders::TRADE_RESTING_IN_AUX,
    }
  }
}

/// FNV-1a, 64 bit: a small stable hash (std's hashers are not stable across releases).
pub struct Fnv(u64);

impl Fnv {
  pub fn new() -> Self {
    Self(0xcbf2_9ce4_8422_2325)
  }
  pub fn bytes(&mut self, b: &[u8]) {
    for &x in b {
      self.0 ^= x as u64;
      self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
    }
  }
  pub fn u64(&mut self, v: u64) {
    self.bytes(&v.to_le_bytes());
  }
  pub fn hex(&self) -> String {
    format!("{:016x}", self.0)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn fnv_matches_the_reference_values() {
    assert_eq!(Fnv::new().hex(), "cbf29ce484222325");
    let mut h = Fnv::new();
    h.bytes(b"a");
    assert_eq!(h.hex(), "af63dc4c8601ec8c");
  }

  #[test]
  fn meta_round_trips_and_an_old_run_has_an_empty_one() {
    let m = RunMeta::collect("abc".into(), 3);
    let back: RunMeta = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
    assert_eq!((back.data_id.as_str(), back.episodes), ("abc", 3));
    assert_eq!(back.n_features, features::N_FEATURES);
    let old: RunMeta = serde_json::from_str("{}").unwrap();
    assert_eq!((old.feature_version, old.git_commit), (0, None));
  }
}
