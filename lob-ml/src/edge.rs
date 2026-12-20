//! Tick-denominated edge of a prediction: what going long the top decile of predictions and
//! short the bottom decile would have gained, gross, mid to mid. IC says how well a signal
//! ranks; this says how many ticks the ranking is worth, which is what a cost has to be
//! compared against. The confidence interval resamples EPISODES, like `ic.rs`.

use crate::ic::ranks;
use crate::rng::Rng;
use lob_proto::stats;
use serde::Serialize;
use std::collections::BTreeMap;

pub const BUCKETS: usize = 10;
/// an episode counts toward "positive in X of Y" only with this many samples in each leg
const MIN_LEG: f64 = 5.0;

#[derive(Serialize, Clone, Debug, Default)]
pub struct Edge {
  /// samples used (0 = not computed: too few samples, or predictions all tied)
  pub n: usize,
  /// mean realised move in ticks per prediction decile, lowest decile first
  pub decile_mean: Vec<f64>,
  pub decile_n: Vec<usize>,
  /// (top decile mean - bottom decile mean) / 2: gross ticks per trade
  pub edge: f64,
  /// 95% bootstrap interval over episodes (equal to `edge` when no bootstrap ran)
  pub lo: f64,
  pub hi: f64,
  /// episodes with enough samples in both legs, and how many of them had a positive edge
  pub episodes: usize,
  pub episodes_positive: usize,
  /// correlation of decile index with decile mean (1 = perfectly increasing)
  pub monotonic: f64,
}

/// Samples and sums of the top-decile leg (long) and the bottom-decile leg (short).
#[derive(Clone, Copy, Default)]
struct Legs {
  nt: f64,
  st: f64,
  nb: f64,
  sb: f64,
}

impl Legs {
  fn add(&mut self, o: &Legs) {
    self.nt += o.nt;
    self.st += o.st;
    self.nb += o.nb;
    self.sb += o.sb;
  }

  fn edge(&self) -> Option<f64> {
    (self.nt > 0.0 && self.nb > 0.0).then(|| (self.st / self.nt - self.sb / self.nb) / 2.0)
  }
}

/// `pred` and `truth` per sample (truth = mid move in ticks), `ep[i]` the episode of sample i.
/// Buckets come from the ranks of `pred` over THESE samples, with ties sharing a bucket.
/// `reps` = bootstrap replicates over episodes (0 = point estimate only).
pub fn decile_edge(pred: &[f64], truth: &[f64], ep: &[u32], reps: usize, seed: u64) -> Edge {
  let n = pred.len();
  if n < 2 * BUCKETS || truth.len() != n || ep.len() != n {
    return Edge::default();
  }
  let r = ranks(pred);
  let (mut sum, mut cnt) = ([0f64; BUCKETS], [0usize; BUCKETS]);
  let mut by: BTreeMap<u32, Legs> = BTreeMap::new();
  for i in 0..n {
    let b = (((r[i] + 0.5) / n as f64 * BUCKETS as f64) as usize).min(BUCKETS - 1);
    sum[b] += truth[i];
    cnt[b] += 1;
    if b == BUCKETS - 1 {
      let l = by.entry(ep[i]).or_default();
      l.nt += 1.0;
      l.st += truth[i];
    } else if b == 0 {
      let l = by.entry(ep[i]).or_default();
      l.nb += 1.0;
      l.sb += truth[i];
    }
  }
  let mut total = Legs::default();
  by.values().for_each(|l| total.add(l));
  let Some(edge) = total.edge() else {
    return Edge::default(); // e.g. every prediction tied: no top or bottom decile exists
  };

  let decile_mean: Vec<f64> = (0..BUCKETS)
    .map(|b| {
      if cnt[b] > 0 {
        sum[b] / cnt[b] as f64
      } else {
        0.0
      }
    })
    .collect();
  let idx: Vec<f64> = (0..BUCKETS).map(|b| b as f64).collect();
  let monotonic = stats::corr(&idx, &ranks(&decile_mean)).unwrap_or(0.0);

  let (mut episodes, mut episodes_positive) = (0, 0);
  for l in by.values() {
    if l.nt >= MIN_LEG && l.nb >= MIN_LEG {
      episodes += 1;
      episodes_positive += (l.edge().unwrap_or(0.0) > 0.0) as usize;
    }
  }

  let (mut lo, mut hi) = (edge, edge);
  let groups: Vec<Legs> = by.into_values().collect();
  if reps > 0 && groups.len() >= 2 {
    let mut rng = Rng::new(seed);
    let mut draws: Vec<f64> = (0..reps)
      .filter_map(|_| {
        let mut s = Legs::default();
        for _ in 0..groups.len() {
          s.add(&groups[rng.below(groups.len())]);
        }
        s.edge()
      })
      .collect();
    if !draws.is_empty() {
      draws.sort_by(|a, b| a.total_cmp(b));
      let at = |q: f64| draws[((draws.len() - 1) as f64 * q).round() as usize];
      lo = at(0.025);
      hi = at(0.975);
    }
  }
  Edge {
    n,
    decile_mean,
    decile_n: cnt.to_vec(),
    edge,
    lo,
    hi,
    episodes,
    episodes_positive,
    monotonic,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// pred = truth = 0..199 in 4 episodes: decile b holds 20b..20b+19, mean 20b + 9.5
  fn data() -> (Vec<f64>, Vec<f64>, Vec<u32>) {
    let x: Vec<f64> = (0..200).map(|i| i as f64).collect();
    let ep: Vec<u32> = (0..200).map(|i| (i % 4) as u32).collect();
    (x.clone(), x, ep)
  }

  #[test]
  fn a_perfect_ranking_has_the_arithmetic_edge() {
    let (pred, truth, ep) = data();
    let e = decile_edge(&pred, &truth, &ep, 0, 1);
    assert_eq!(e.n, 200);
    assert!(e.decile_n.iter().all(|&c| c == 20));
    assert!((e.decile_mean[0] - 9.5).abs() < 1e-9 && (e.decile_mean[9] - 189.5).abs() < 1e-9);
    assert!((e.edge - 90.0).abs() < 1e-9); // (189.5 - 9.5) / 2
    assert_eq!((e.lo, e.hi), (e.edge, e.edge)); // no bootstrap asked for
    assert_eq!((e.episodes, e.episodes_positive), (4, 4)); // 5 samples per leg per episode
    assert!(e.monotonic > 0.99);
  }

  #[test]
  fn a_reversed_signal_loses_and_the_interval_is_ordered() {
    let (pred, truth, ep) = data();
    let rev: Vec<f64> = pred.iter().map(|p| -p).collect();
    let e = decile_edge(&rev, &truth, &ep, 0, 1);
    assert!((e.edge + 90.0).abs() < 1e-9 && e.episodes_positive == 0 && e.monotonic < -0.99);
    let b = decile_edge(&pred, &truth, &ep, 200, 1);
    assert!(b.lo <= b.hi && b.lo > 80.0);
  }

  #[test]
  fn tied_predictions_or_too_few_samples_give_nothing() {
    let (_, truth, ep) = data();
    assert_eq!(decile_edge(&vec![1.0; 200], &truth, &ep, 0, 1).n, 0);
    assert_eq!(decile_edge(&[1.0, 2.0], &[1.0, 2.0], &[0, 0], 0, 1).n, 0);
  }
}
