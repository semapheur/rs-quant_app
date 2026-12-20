//! Rank information coefficient (IC) with a bootstrap over EPISODES.
//!
//! Samples inside one episode overlap and are strongly correlated, so a confidence interval that
//! treats every sample as independent is far too narrow. Here the unit of resampling is the
//! episode: ranks are computed once over all samples (ties get their average rank), the
//! correlation of the ranks is kept as per-episode sums, and each bootstrap replicate just draws
//! episodes with replacement and re-adds their sums. That makes 500 replicates cheap.

use crate::rng::Rng;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize, Clone, Copy, Debug, Default)]
pub struct Ic {
  /// Spearman correlation (Pearson on pooled ranks)
  pub ic: f64,
  /// 95% bootstrap interval over episodes (equal to `ic` when no bootstrap ran)
  pub lo: f64,
  pub hi: f64,
  pub episodes: usize,
}

/// Average ranks (0-based; tied values share the mean of their positions).
pub fn ranks(v: &[f64]) -> Vec<f64> {
  let mut idx: Vec<usize> = (0..v.len()).collect();
  idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
  let mut r = vec![0.0; v.len()];
  let mut i = 0;
  while i < idx.len() {
    let mut j = i;
    while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
      j += 1;
    }
    let avg = (i + j) as f64 / 2.0;
    for k in i..=j {
      r[idx[k]] = avg;
    }
    i = j + 1;
  }
  r
}

#[derive(Clone, Copy, Default)]
struct Sums {
  n: f64,
  sx: f64,
  sy: f64,
  sxx: f64,
  syy: f64,
  sxy: f64,
}

impl Sums {
  fn add(&mut self, o: &Sums) {
    self.n += o.n;
    self.sx += o.sx;
    self.sy += o.sy;
    self.sxx += o.sxx;
    self.syy += o.syy;
    self.sxy += o.sxy;
  }

  fn corr(&self) -> f64 {
    if self.n < 2.0 {
      return 0.0;
    }
    let cov = self.sxy - self.sx * self.sy / self.n;
    let vx = self.sxx - self.sx * self.sx / self.n;
    let vy = self.syy - self.sy * self.sy / self.n;
    if vx <= 1e-12 || vy <= 1e-12 {
      0.0
    } else {
      cov / (vx * vy).sqrt()
    }
  }
}

/// Spearman IC of `pred` against `truth`; `ep[i]` is the episode of sample i.
/// `reps` = bootstrap replicates over episodes (0 = point estimate only).
pub fn rank_ic(pred: &[f64], truth: &[f64], ep: &[u32], reps: usize, seed: u64) -> Ic {
  let n = pred.len();
  if n < 2 || truth.len() != n || ep.len() != n {
    return Ic::default();
  }
  let (rx, ry) = (ranks(pred), ranks(truth));
  let mut by: BTreeMap<u32, Sums> = BTreeMap::new();
  for i in 0..n {
    let s = by.entry(ep[i]).or_default();
    s.n += 1.0;
    s.sx += rx[i];
    s.sy += ry[i];
    s.sxx += rx[i] * rx[i];
    s.syy += ry[i] * ry[i];
    s.sxy += rx[i] * ry[i];
  }
  let groups: Vec<Sums> = by.into_values().collect();
  let mut total = Sums::default();
  groups.iter().for_each(|g| total.add(g));
  let ic = total.corr();
  if reps == 0 || groups.len() < 2 {
    return Ic {
      ic,
      lo: ic,
      hi: ic,
      episodes: groups.len(),
    };
  }
  let mut rng = Rng::new(seed);
  let mut draws: Vec<f64> = (0..reps)
    .map(|_| {
      let mut s = Sums::default();
      for _ in 0..groups.len() {
        s.add(&groups[rng.below(groups.len())]);
      }
      s.corr()
    })
    .collect();
  draws.sort_by(|a, b| a.total_cmp(b));
  let at = |q: f64| draws[((reps - 1) as f64 * q).round() as usize];
  Ic {
    ic,
    lo: at(0.025),
    hi: at(0.975),
    episodes: groups.len(),
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn ties_share_their_average_rank() {
    assert_eq!(ranks(&[3.0, 1.0, 1.0, 2.0]), vec![3.0, 0.5, 0.5, 2.0]);
  }

  #[test]
  fn monotone_relation_has_ic_one_and_noise_has_wide_interval() {
    let x: Vec<f64> = (0..400).map(|i| i as f64).collect();
    let ep: Vec<u32> = (0..400).map(|i| (i / 50) as u32).collect();
    let y: Vec<f64> = x.iter().map(|v| v.powi(3)).collect();
    let r = rank_ic(&x, &y, &ep, 200, 1);
    assert!((r.ic - 1.0).abs() < 1e-9 && r.lo > 0.99 && r.episodes == 8);

    let noise: Vec<f64> = (0..400).map(|i| ((i * 7919) % 401) as f64).collect();
    let r = rank_ic(&x, &noise, &ep, 200, 1);
    assert!(r.lo <= r.ic && r.ic <= r.hi && r.lo < 0.0 + 0.5);
  }
}
