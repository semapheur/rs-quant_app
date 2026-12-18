//! Samples, splits, normalisation and labels.
//!
//! A sample is (episode, t): the input is the window of feature rows ending at step t,
//! the label looks `horizon` steps ahead. Splits are by EPISODE, never by sample, so
//! neighbouring (almost identical) windows can't straddle train and test.
//!
//! Episodes can be held "light": everything except the (large) feature matrix stays in
//! memory, and the features are loaded from the cache only for the episodes in use. That is
//! what makes streaming possible: the normalisation statistics and the per-step mid prices
//! (all that sampling and labelling need) are tiny, so they stay resident for every episode.

use crate::cache;
use crate::features::{self, EpisodeData, N_FEATURES};
use crate::rng::Rng;
use lob_data::Episode;
use lob_proto::ModelKind;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
  fs, io,
  path::{Path, PathBuf},
};

/// Per-episode sums for the normalisation (rows after the warm-up only).
struct FeatStats {
  sum: Vec<f64>,
  sq: Vec<f64>,
  n: f64,
}

impl FeatStats {
  fn of(feats: &[f32], warmup_steps: usize) -> Self {
    let (mut sum, mut sq, mut n) = (vec![0f64; N_FEATURES], vec![0f64; N_FEATURES], 0f64);
    for row in feats.chunks_exact(N_FEATURES).skip(warmup_steps) {
      for (f, v) in row.iter().enumerate() {
        sum[f] += *v as f64;
        sq[f] += (*v as f64).powi(2);
      }
      n += 1.0;
    }
    Self { sum, sq, n }
  }
}

pub struct Dataset {
  pub eps: Vec<EpisodeData>,
  pub window: usize,
  pub horizon: usize,
  stats: Vec<FeatStats>,
  dirs: Vec<PathBuf>,
}

#[derive(Clone, Copy, Debug)]
pub struct Sample {
  pub ep: u32,
  pub t: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Norm {
  pub mean: Vec<f32>,
  pub std: Vec<f32>,
}

/// How mid-price moves become classes: down < -theta <= flat <= theta < up (ticks).
#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub struct LabelSpec {
  pub theta: f64,
  /// std of the raw move, to scale the regression target
  pub delta_std: f64,
}

impl LabelSpec {
  pub fn class(&self, delta: f64) -> usize {
    if delta < -self.theta {
      0
    } else if delta > self.theta {
      2
    } else {
      1
    }
  }
}

#[derive(Clone)]
pub struct Split {
  pub train: Vec<usize>,
  pub val: Vec<usize>,
  pub test: Vec<usize>,
}

impl Split {
  /// Every episode in any part, sorted and without duplicates.
  pub fn all(&self) -> Vec<usize> {
    let mut v: Vec<usize> = self
      .train
      .iter()
      .chain(&self.val)
      .chain(&self.test)
      .copied()
      .collect();
    v.sort_unstable();
    v.dedup();
    v
  }

  /// At most `max` episodes from each part, chosen reproducibly from `seed`.
  pub fn bounded(&self, max: usize, seed: u64) -> Split {
    let take = |v: &[usize], salt: u64| {
      let mut v = v.to_vec();
      Rng::new(seed ^ salt).shuffle(&mut v);
      v.truncate(max);
      v.sort_unstable();
      v
    };
    Split {
      train: take(&self.train, 1),
      val: take(&self.val, 2),
      test: take(&self.test, 3),
    }
  }
}

impl Dataset {
  /// Build a dataset from in-memory episodes (tests; `load` builds real ones).
  #[cfg(test)]
  pub fn new(eps: Vec<EpisodeData>, window: usize, horizon: usize) -> Self {
    let stats = eps
      .iter()
      .map(|e| FeatStats::of(&e.feats, e.warmup_steps))
      .collect();
    let dirs = vec![PathBuf::new(); eps.len()];
    Self {
      eps,
      window: window.max(1),
      horizon: horizon.max(1),
      stats,
      dirs,
    }
  }

  /// Load and featurise every `ep-*` folder (flagged episodes are skipped unless asked for).
  /// With `use_cache`, features are read from / written to `features-v1.bin` in each episode
  /// folder, so only the first run pays for replaying the event logs. With `light`, the
  /// feature matrices are dropped after their statistics are taken; fetch the ones you
  /// need with `load_feats` (this needs the cache).
  pub fn load(
    dir: &Path,
    window: usize,
    horizon: usize,
    include_flagged: bool,
    limit: Option<usize>,
    use_cache: bool,
    light: bool,
  ) -> io::Result<Self> {
    let mut dirs: Vec<_> = fs::read_dir(dir)?
      .filter_map(|e| e.ok().map(|e| e.path()))
      .filter(|p| {
        p.is_dir()
          && p
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("ep-"))
      })
      .collect();
    dirs.sort();
    if let Some(n) = limit {
      dirs.truncate(n);
    }
    let loaded: Vec<io::Result<Option<(EpisodeData, FeatStats, PathBuf)>>> = dirs
      .par_iter()
      .map(|d| {
        let manifest = lob_data::read_manifest(d)?;
        if !include_flagged && !manifest.health.ok {
          return Ok(None);
        }
        let name = d.file_name().unwrap().to_string_lossy().into_owned();
        let fp = cache::fingerprint(d, &manifest)?;
        let mut data = match use_cache
          .then(|| cache::load(d, &fp, name.clone()))
          .flatten()
        {
          Some(hit) => hit,
          None => {
            let built = features::build(name, &Episode::load(d)?);
            if use_cache {
              let _ = cache::store(d, &fp, &built); // a failed cache write is not an error
            }
            built
          }
        };
        let stats = FeatStats::of(&data.feats, data.warmup_steps);
        if light {
          data.feats = Vec::new();
        }
        Ok(Some((data, stats, d.clone())))
      })
      .collect();
    let (mut eps, mut stats, mut paths) = (Vec::new(), Vec::new(), Vec::new());
    for r in loaded {
      if let Some((e, s, p)) = r? {
        eps.push(e);
        stats.push(s);
        paths.push(p);
      }
    }
    Ok(Self {
      eps,
      window: window.max(1),
      horizon: horizon.max(1),
      stats,
      dirs: paths,
    })
  }

  /// Make sure the feature matrices of these episodes are in memory (loaded from the cache,
  /// or rebuilt from the event log if there is none).
  pub fn load_feats(&mut self, ids: &[usize]) -> io::Result<()> {
    let mut need: Vec<usize> = ids
      .iter()
      .copied()
      .filter(|&i| self.eps[i].feats.is_empty())
      .collect();
    need.sort_unstable();
    need.dedup();
    let loaded: Vec<io::Result<(usize, Vec<f32>)>> = need
      .par_iter()
      .map(|&i| {
        let dir = &self.dirs[i];
        let manifest = lob_data::read_manifest(dir)?;
        let fp = cache::fingerprint(dir, &manifest)?;
        let name = self.eps[i].name.clone();
        let feats = match cache::load(dir, &fp, name.clone()) {
          Some(d) => d.feats,
          None => features::build(name, &Episode::load(dir)?).feats,
        };
        Ok((i, feats))
      })
      .collect();
    for r in loaded {
      let (i, feats) = r?;
      self.eps[i].feats = feats;
    }
    Ok(())
  }

  /// Free the feature matrices of these episodes (they can be loaded again later).
  pub fn unload(&mut self, ids: &[usize]) {
    for &i in ids {
      self.eps[i].feats = Vec::new();
    }
  }

  pub fn split(&self, seed: u64) -> Split {
    let mut idx: Vec<usize> = (0..self.eps.len()).collect();
    Rng::new(seed).shuffle(&mut idx);
    let n = idx.len();
    let n_test = ((n as f64 * 0.15).round() as usize)
      .max(1)
      .min(n.saturating_sub(2));
    let n_val = ((n as f64 * 0.15).round() as usize)
      .max(1)
      .min(n.saturating_sub(n_test + 1));
    let test = idx.split_off(n - n_test);
    let val = idx.split_off(idx.len() - n_val);
    Split {
      train: idx,
      val,
      test,
    }
  }

  /// Train and validate on every simulator model except `held_out`; test on ALL episodes of
  /// `held_out`. The closest thing to a transfer test before real data exists.
  pub fn split_holdout(&self, held_out: ModelKind, seed: u64) -> Option<Split> {
    let (test, mut rest): (Vec<usize>, Vec<usize>) =
      (0..self.eps.len()).partition(|&i| self.eps[i].kind == held_out);
    if test.is_empty() || rest.len() < 3 {
      return None;
    }
    Rng::new(seed).shuffle(&mut rest);
    let n_val = ((rest.len() as f64 * 0.15).round() as usize)
      .max(1)
      .min(rest.len() - 1);
    let val = rest.split_off(rest.len() - n_val);
    Some(Split {
      train: rest,
      val,
      test,
    })
  }

  /// All valid samples in the given episodes, every `stride` steps.
  /// Valid = after the warm-up, a full window behind, a mid price now and at the horizon.
  /// Needs only the per-step mid prices, so it works on light episodes.
  pub fn samples(&self, eps: &[usize], stride: usize) -> Vec<Sample> {
    let mut out = Vec::new();
    for &e in eps {
      let d = &self.eps[e];
      let start = d.warmup_steps.max(self.window - 1);
      let end = d.steps.saturating_sub(self.horizon);
      let mut t = start;
      while t < end {
        if d.mid[t].is_finite() && d.mid[t + self.horizon].is_finite() {
          out.push(Sample {
            ep: e as u32,
            t: t as u32,
          });
        }
        t += stride.max(1);
      }
    }
    out
  }

  /// Mid-price change over the horizon, in ticks.
  pub fn delta(&self, s: Sample) -> f64 {
    let d = &self.eps[s.ep as usize];
    d.mid[s.t as usize + self.horizon] - d.mid[s.t as usize]
  }

  /// Normalisation from the given episodes, using the stored per-episode sums (no feature
  /// matrix needs to be in memory).
  pub fn fit_norm(&self, eps: &[usize]) -> Norm {
    let (mut sum, mut sq, mut n) = (vec![0f64; N_FEATURES], vec![0f64; N_FEATURES], 0f64);
    for &e in eps {
      let s = &self.stats[e];
      for f in 0..N_FEATURES {
        sum[f] += s.sum[f];
        sq[f] += s.sq[f];
      }
      n += s.n;
    }
    let n = n.max(1.0);
    let mean: Vec<f64> = sum.iter().map(|s| s / n).collect();
    Norm {
      std: (0..N_FEATURES)
        .map(|f| ((sq[f] / n - mean[f] * mean[f]).max(0.0).sqrt().max(1e-6)) as f32)
        .collect(),
      mean: mean.iter().map(|m| *m as f32).collect(),
    }
  }

  /// Thresholds from training samples: `flat_frac` of moves fall in the flat class.
  pub fn fit_labels(&self, train: &[Sample], flat_frac: f64) -> LabelSpec {
    let deltas: Vec<f64> = train.iter().map(|s| self.delta(*s)).collect();
    let mut abs: Vec<f64> = deltas.iter().map(|d| d.abs()).collect();
    abs.sort_by(|a, b| a.total_cmp(b));
    let theta = if abs.is_empty() {
      0.0
    } else {
      abs[((abs.len() - 1) as f64 * flat_frac).round() as usize]
    };
    let n = deltas.len().max(1) as f64;
    let mean = deltas.iter().sum::<f64>() / n;
    let var = deltas.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / n;
    LabelSpec {
      theta,
      delta_std: var.sqrt().max(1e-6),
    }
  }

  /// Host reference for a batch, laid out [batch, feature, time], normalised. Training uses
  /// `gpu::DeviceData::x`, which gathers the same values on the device; a test checks they agree.
  #[allow(dead_code)]
  pub fn x_batch(&self, samples: &[Sample], norm: &Norm) -> Vec<f32> {
    let (t_len, f_len) = (self.window, N_FEATURES);
    let mut x = vec![0f32; samples.len() * f_len * t_len];
    for (b, s) in samples.iter().enumerate() {
      let d = &self.eps[s.ep as usize];
      let first = s.t as usize + 1 - t_len;
      for t in 0..t_len {
        let row = &d.feats[(first + t) * f_len..(first + t + 1) * f_len];
        for f in 0..f_len {
          x[b * f_len * t_len + f * t_len + t] = (row[f] - norm.mean[f]) / norm.std[f];
        }
      }
    }
    x
  }

  /// Hand-made summary of the window for the "raw features" control: the normalised last
  /// row followed by the mean of the normalised rows. No learned encoder, same information.
  /// The episode's features must be loaded.
  pub fn raw_summary(&self, s: Sample, norm: &Norm, out: &mut Vec<f32>) {
    let d = &self.eps[s.ep as usize];
    let first = s.t as usize + 1 - self.window;
    let mut mean = vec![0f32; N_FEATURES];
    for t in first..=s.t as usize {
      let row = &d.feats[t * N_FEATURES..(t + 1) * N_FEATURES];
      for f in 0..N_FEATURES {
        mean[f] += (row[f] - norm.mean[f]) / norm.std[f] / self.window as f32;
      }
    }
    let last = &d.feats[s.t as usize * N_FEATURES..(s.t as usize + 1) * N_FEATURES];
    out.extend((0..N_FEATURES).map(|f| (last[f] - norm.mean[f]) / norm.std[f]));
    out.extend(mean);
  }
}

/// Keep at most `max` samples, evenly spread.
pub fn thin(mut v: Vec<Sample>, max: usize) -> Vec<Sample> {
  if v.len() <= max || max == 0 {
    return v;
  }
  let step = v.len() as f64 / max as f64;
  let picked: Vec<Sample> = (0..max).map(|i| v[(i as f64 * step) as usize]).collect();
  v.clear();
  picked
}

#[cfg(test)]
mod tests {
  use super::*;

  fn episode(mid: Vec<f64>) -> EpisodeData {
    let steps = mid.len();
    EpisodeData {
      name: "e".into(),
      kind: ModelKind::Stylized,
      steps,
      warmup_steps: 2,
      feats: vec![0.0; steps * N_FEATURES],
      mid,
      hidden_names: vec![],
      hidden: vec![],
    }
  }

  #[test]
  fn samples_respect_warmup_window_and_horizon() {
    let ds = Dataset::new(vec![episode((0..20).map(|i| i as f64).collect())], 5, 3);
    let s = ds.samples(&[0], 1);
    assert_eq!(s.first().unwrap().t, 4); // window needs 5 rows
    assert_eq!(s.last().unwrap().t, 16); // 16 + 3 = 19 is the last step
    assert_eq!(ds.delta(s[0]), 3.0);
  }

  #[test]
  fn flat_fraction_sets_theta() {
    let mid: Vec<f64> = (0..200).map(|i| ((i * 7) % 5) as f64).collect();
    let ds = Dataset::new(vec![episode(mid)], 1, 1);
    let s = ds.samples(&[0], 1);
    let spec = ds.fit_labels(&s, 0.5);
    let flats = s.iter().filter(|x| spec.class(ds.delta(**x)) == 1).count();
    assert!(flats as f64 >= 0.5 * s.len() as f64 - 1.0);
  }

  #[test]
  fn norm_comes_from_stored_stats_even_when_features_are_dropped() {
    let mut e = episode(vec![1.0; 10]);
    e.feats = (0..10 * N_FEATURES).map(|i| (i % 7) as f32).collect();
    let mut ds = Dataset::new(vec![e], 1, 1);
    let before = ds.fit_norm(&[0]);
    ds.unload(&[0]);
    let after = ds.fit_norm(&[0]);
    assert_eq!(before.mean, after.mean);
    assert_eq!(before.std, after.std);
  }

  #[test]
  fn holdout_puts_every_episode_of_the_kind_in_test() {
    let mut eps: Vec<EpisodeData> = (0..8).map(|_| episode(vec![1.0; 10])).collect();
    eps[2].kind = ModelKind::Hawkes;
    eps[5].kind = ModelKind::Hawkes;
    let ds = Dataset::new(eps, 1, 1);
    let sp = ds.split_holdout(ModelKind::Hawkes, 1).unwrap();
    let mut test = sp.test.clone();
    test.sort();
    assert_eq!(test, vec![2, 5]);
    assert!(sp
      .train
      .iter()
      .chain(&sp.val)
      .all(|&i| ds.eps[i].kind != ModelKind::Hawkes));
    assert!(ds.split_holdout(ModelKind::Agents, 1).is_none());
  }

  #[test]
  fn split_has_all_parts_and_no_overlap() {
    let ds = Dataset::new((0..10).map(|_| episode(vec![1.0; 10])).collect(), 1, 1);
    let sp = ds.split(3);
    assert!(!sp.train.is_empty() && !sp.val.is_empty() && !sp.test.is_empty());
    assert_eq!(sp.all().len(), 10);
  }

  #[test]
  fn bounded_split_is_a_reproducible_subset() {
    let ds = Dataset::new((0..40).map(|_| episode(vec![1.0; 10])).collect(), 1, 1);
    let sp = ds.split(3);
    let (a, b) = (sp.bounded(3, 9), sp.bounded(3, 9));
    assert_eq!(
      (a.train.clone(), a.val.clone(), a.test.clone()),
      (b.train, b.val, b.test)
    );
    assert!(a.train.len() <= 3 && a.val.len() <= 3 && a.test.len() <= 3);
    assert!(a.train.iter().all(|e| sp.train.contains(e)));
  }
}
