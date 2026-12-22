//! Representation evaluation on a FROZEN encoder.
//!
//! Two probes, each compared against two controls so a number means something:
//!   * latent recovery: ridge regression from the representation to each hidden simulator
//!     variable (fundamental value, volatility multiplier, excitation...), R-squared on
//!     held-out episodes;
//!   * direction: ridge classifier from the representation to up / flat / down.
//! Sources: the trained encoder, an UNTRAINED encoder of the same shape (random features
//! are surprisingly strong, so a trained encoder must beat this), and hand-made raw
//! features (last row plus window mean). The value of training is the gain over both.

use std::collections::BTreeMap;

use crate::dataset::{thin, Dataset, LabelSpec, Norm, Sample, Split};
use crate::features::N_FEATURES;
use crate::gpu::{DeviceData, EVAL_BATCH};
use crate::model::{to_vec, Encoder};
use crate::rng::Rng;
use burn::tensor::Device;
use lob_proto::ModelKind;
use serde::Serialize;

const MAX_PROBE_SAMPLES: usize = 8_000;
const MAX_DIRECTION_SAMPLES: usize = 20_000;

#[derive(Serialize, Clone, Debug)]
pub struct ProbeRow {
  pub model: String,
  pub latent: String,
  /// which episodes the probe was fitted on
  pub fit_on: String,
  pub n_train: usize,
  pub n_test: usize,
  pub r2_encoder: f64,
  pub r2_random: f64,
  pub r2_raw: f64,
}

#[derive(Serialize, Clone, Debug)]
pub struct DirRow {
  pub eval_set: String,
  pub n: usize,
  pub majority: f64,
  pub acc_encoder: f64,
  pub acc_random: f64,
  pub acc_raw: f64,
  pub acc_shuffled: f64,
  pub acc_rotated: f64,
}

#[derive(Serialize, Clone, Debug, Default)]
pub struct Suite {
  pub latents: Vec<ProbeRow>,
  pub direction: Vec<DirRow>,
}

pub struct Ridge {
  d: usize,
  k: usize,
  x_mean: Vec<f64>,
  x_std: Vec<f64>,
  y_mean: Vec<f64>,
  w: Vec<f64>, // d x k, row-major
}

/// Solve A X = B for symmetric positive definite A (d x d) by Cholesky; B is d x k, row-major.
fn cholesky_solve(mut a: Vec<f64>, d: usize, mut b: Vec<f64>, k: usize) -> Option<Vec<f64>> {
  for i in 0..d {
    for j in 0..=i {
      let mut s = a[i * d + j];
      for p in 0..j {
        s -= a[i * d + p] * a[j * d + p];
      }
      if i == j {
        if s <= 1e-12 {
          return None;
        }
        a[i * d + i] = s.sqrt();
      } else {
        a[i * d + j] = s / a[j * d + j];
      }
    }
  }
  for c in 0..k {
    for i in 0..d {
      let mut s = b[i * k + c];
      for p in 0..i {
        s -= a[i * d + p] * b[p * k + c];
      }
      b[i * k + c] = s / a[i * d + i];
    }
    for i in (0..d).rev() {
      let mut s = b[i * k + c];
      for p in i + 1..d {
        s -= a[p * d + i] * b[p * k + c];
      }
      b[i * k + c] = s / a[i * d + i];
    }
  }
  Some(b)
}

impl Ridge {
  /// x: n x d, y: n x k (row-major). Columns of x are standardised internally.
  pub fn fit(x: &[f32], y: &[f32], n: usize, d: usize, k: usize, lambda: f64) -> Option<Self> {
    let nf = n as f64;
    let mut x_mean = vec![0f64; d];
    let mut x_std = vec![0f64; d];
    let mut y_mean = vec![0f64; k];
    for r in 0..n {
      for f in 0..d {
        x_mean[f] += x[r * d + f] as f64 / nf;
      }
      for c in 0..k {
        y_mean[c] += y[r * k + c] as f64 / nf;
      }
    }
    for r in 0..n {
      for f in 0..d {
        x_std[f] += (x[r * d + f] as f64 - x_mean[f]).powi(2) / nf;
      }
    }
    for s in &mut x_std {
      *s = s.sqrt().max(1e-8);
    }
    let mut a = vec![0f64; d * d];
    let mut b = vec![0f64; d * k];
    let mut row = vec![0f64; d];
    for r in 0..n {
      for f in 0..d {
        row[f] = (x[r * d + f] as f64 - x_mean[f]) / x_std[f];
      }
      for i in 0..d {
        for j in 0..=i {
          a[i * d + j] += row[i] * row[j] / nf;
        }
        for c in 0..k {
          b[i * k + c] += row[i] * (y[r * k + c] as f64 - y_mean[c]) / nf;
        }
      }
    }
    for i in 0..d {
      a[i * d + i] += lambda;
      for j in 0..i {
        a[j * d + i] = a[i * d + j];
      }
    }
    let w = cholesky_solve(a, d, b, k)?;
    Some(Self {
      d,
      k,
      x_mean,
      x_std,
      y_mean,
      w,
    })
  }

  pub fn predict(&self, x: &[f32], n: usize) -> Vec<f64> {
    let mut out = vec![0f64; n * self.k];
    for r in 0..n {
      for c in 0..self.k {
        let mut s = self.y_mean[c];
        for f in 0..self.d {
          s += (x[r * self.d + f] as f64 - self.x_mean[f]) / self.x_std[f] * self.w[f * self.k + c];
        }
        out[r * self.k + c] = s;
      }
    }
    out
  }
}

/// R-squared per column; 0 when the target is constant.
pub fn r2(y: &[f32], pred: &[f64], n: usize, k: usize) -> Vec<f64> {
  (0..k)
    .map(|c| {
      let mean = (0..n).map(|r| y[r * k + c] as f64).sum::<f64>() / n as f64;
      let sst: f64 = (0..n).map(|r| (y[r * k + c] as f64 - mean).powi(2)).sum();
      let sse: f64 = (0..n)
        .map(|r| (y[r * k + c] as f64 - pred[r * k + c]).powi(2))
        .sum();
      if sst <= 1e-12 {
        0.0
      } else {
        1.0 - sse / sst
      }
    })
    .collect()
}

#[derive(Clone, Copy)]
enum Src {
  Trained,
  Random,
  Raw,
}

const SOURCES: [Src; 3] = [Src::Trained, Src::Random, Src::Raw];

pub fn embed_samples(
  enc: &Encoder,
  data: &DeviceData,
  samples: &[Sample],
  device: &Device,
) -> Vec<f32> {
  let mut out = Vec::with_capacity(samples.len() * 64);
  for chunk in samples.chunks(EVAL_BATCH) {
    out.extend(to_vec(enc.pooled(data.x(chunk, device))));
  }
  out
}

/// Anything that turns grid samples (episode, step) into fixed-size representations.
pub trait Embedder {
  fn dim(&self) -> usize;
  fn embed(&self, ds: &Dataset, samples: &[Sample]) -> Vec<f32>;
  fn covers(&self, _s: Sample) -> bool {
    true
  }
}

/// The grid encoders (supervised, masked, jepa): windows gathered from device-resident rows.
pub struct GridEmbedder<'a> {
  pub enc: &'a Encoder,
  pub data: &'a DeviceData,
  pub device: &'a Device,
  pub dim: usize,
}

impl Embedder for GridEmbedder<'_> {
  fn dim(&self) -> usize {
    self.dim
  }
  fn embed(&self, _ds: &Dataset, samples: &[Sample]) -> Vec<f32> {
    embed_samples(self.enc, self.data, samples, self.device)
  }
}

struct Feats<'a> {
  trained: &'a dyn Embedder,
  random: &'a dyn Embedder,
  ds: &'a Dataset,
  norm: &'a Norm,
}

impl Feats<'_> {
  fn get(&self, src: Src, samples: &[Sample]) -> (Vec<f32>, usize) {
    match src {
      Src::Trained => (self.trained.embed(self.ds, samples), self.trained.dim()),
      Src::Random => (self.random.embed(self.ds, samples), self.random.dim()),
      Src::Raw => {
        let mut v = Vec::with_capacity(samples.len() * 2 * N_FEATURES);
        for s in samples {
          self.ds.raw_summary(*s, self.norm, &mut v);
        }
        (v, 2 * N_FEATURES)
      }
    }
  }

  fn hidden(&self, samples: &[Sample], k: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(samples.len() * k);
    for s in samples {
      let d = &self.ds.eps[s.ep as usize];
      y.extend_from_slice(&d.hidden[s.t as usize * k..(s.t as usize + 1) * k]);
    }
    y
  }

  fn keep(&self, mut v: Vec<Sample>) -> Vec<Sample> {
    v.retain(|&s| self.trained.covers(s));
    v
  }
}

fn latent_probes(f: &Feats, split: &Split) -> Vec<ProbeRow> {
  let mut rows = Vec::new();
  for kind in ModelKind::ALL {
    let pick = |ids: &[usize]| -> Vec<usize> {
      ids
        .iter()
        .copied()
        .filter(|&e| f.ds.eps[e].kind == kind)
        .collect()
    };
    let (tr_eps, te_eps) = (pick(&split.train), pick(&split.test));
    let Some(first) = tr_eps.first().or(te_eps.first()) else {
      continue;
    };
    let names = f.ds.eps[*first].hidden_names.clone();
    if names.is_empty() || te_eps.is_empty() {
      continue;
    }
    // a model the encoder never trained on: fit the probe on half of its test episodes
    let (fit_eps, eval_eps, fit_on) = if !tr_eps.is_empty() {
      (tr_eps, te_eps, "train episodes")
    } else if te_eps.len() >= 2 {
      let h = te_eps.len() / 2;
      (
        te_eps[..h].to_vec(),
        te_eps[h..].to_vec(),
        "half of the held-out episodes",
      )
    } else {
      continue;
    };
    let k = names.len();
    let tr = thin(f.keep(f.ds.samples(&fit_eps, 3)), MAX_PROBE_SAMPLES);
    let te = thin(f.keep(f.ds.samples(&eval_eps, 3)), MAX_PROBE_SAMPLES);
    if tr.len() < 100 || te.len() < 100 {
      continue;
    }
    let (ytr, yte) = (f.hidden(&tr, k), f.hidden(&te, k));
    let r2s: Vec<Vec<f64>> = SOURCES
      .iter()
      .map(|&src| {
        let ((xtr, d), (xte, _)) = (f.get(src, &tr), f.get(src, &te));
        match Ridge::fit(&xtr, &ytr, tr.len(), d, k, 1e-3) {
          Some(r) => r2(&yte, &r.predict(&xte, te.len()), te.len(), k),
          None => vec![f64::NAN; k],
        }
      })
      .collect();
    for (i, name) in names.iter().enumerate() {
      rows.push(ProbeRow {
        model: kind.info().name.to_string(),
        latent: name.clone(),
        fit_on: fit_on.to_string(),
        n_train: tr.len(),
        n_test: te.len(),
        r2_encoder: r2s[0][i],
        r2_random: r2s[1][i],
        r2_raw: r2s[2][i],
      });
    }
  }
  rows
}

/// Permute the labels among the samples of each episode (class balance per episode is kept).
fn shuffled_within_episode(tr: &[Sample], labels: &[usize], seed: u64) -> Vec<usize> {
  let mut by: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
  for (i, s) in tr.iter().enumerate() {
    by.entry(s.ep).or_default().push(i);
  }
  let mut rng = Rng::new(seed);
  let mut out = labels.to_vec();
  for idx in by.values() {
    let mut l: Vec<usize> = idx.iter().map(|&i| labels[i]).collect();
    rng.shuffle(&mut l);
    for (&i, v) in idx.iter().zip(l) {
      out[i] = v;
    }
  }
  out
}

/// Rotate the labels inside each episode by half its samples. Class counts and the run
/// structure of the labels are kept; only the pairing with the windows is broken.
fn rotated_within_episode(tr: &[Sample], labels: &[usize]) -> Vec<usize> {
  let mut by: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
  for (i, s) in tr.iter().enumerate() {
    by.entry(s.ep).or_default().push(i);
  }
  let mut out = labels.to_vec();
  for idx in by.values_mut() {
    idx.sort_by_key(|&i| tr[i].t); // time order, whatever order the samples came in
    let n = idx.len();
    if n < 2 {
      continue;
    }
    let shift = n / 2;
    for (j, &i) in idx.iter().enumerate() {
      out[i] = labels[idx[(j + shift) % n]];
    }
  }
  out
}

fn one_hot(labels: &[usize]) -> Vec<f32> {
  let mut y = vec![0f32; labels.len() * 3];
  for (i, &c) in labels.iter().enumerate() {
    y[i * 3 + c] = 1.0;
  }
  y
}

fn accuracy(r: &Ridge, x: &[f32], labels: &[usize]) -> f64 {
  let p = r.predict(x, labels.len());
  let hits = (0..labels.len())
    .filter(|&i| {
      let row = &p[i * 3..i * 3 + 3];
      (0..3).max_by(|a, b| row[*a].total_cmp(&row[*b])).unwrap() == labels[i]
    })
    .count();
  hits as f64 / labels.len() as f64
}

fn direction_probes(
  f: &Feats,
  split: &Split,
  lab: &LabelSpec,
  sets: &[(&str, &[Sample])],
) -> Vec<DirRow> {
  let tr = thin(f.keep(f.ds.samples(&split.train, 2)), MAX_DIRECTION_SAMPLES);
  if tr.is_empty() {
    return vec![];
  }
  let labels_tr: Vec<usize> = tr.iter().map(|x| lab.class(f.ds.delta(*x))).collect();
  let ytr = one_hot(&labels_tr);
  // features of the training samples, once per source (the controls reuse the encoder's)
  let train_x: Vec<(Vec<f32>, usize)> = SOURCES.iter().map(|&s| f.get(s, &tr)).collect();
  let fitted: Vec<Option<Ridge>> = train_x
    .iter()
    .map(|(x, d)| Ridge::fit(x, &ytr, tr.len(), *d, 3, 1e-2))
    .collect();
  let control =
    |ys: &[usize]| Ridge::fit(&train_x[0].0, &one_hot(ys), tr.len(), train_x[0].1, 3, 1e-2);
  let shuffled_fit = control(&shuffled_within_episode(&tr, &labels_tr, 99));
  let rotated_fit = control(&rotated_within_episode(&tr, &labels_tr));

  let mut rows = Vec::new();
  for (name, set) in sets {
    let set = f.keep(set.to_vec());
    if set.is_empty() {
      continue;
    }
    let labels: Vec<usize> = set.iter().map(|s| lab.class(f.ds.delta(*s))).collect();
    let mut counts = [0usize; 3];
    labels.iter().for_each(|&c| counts[c] += 1);
    let set_x: Vec<(Vec<f32>, usize)> = SOURCES.iter().map(|&s| f.get(s, &set)).collect();
    let accs: Vec<f64> = fitted
      .iter()
      .zip(&set_x)
      .map(|(r, (x, _))| r.as_ref().map_or(f64::NAN, |r| accuracy(r, x, &labels)))
      .collect();
    let score = |r: &Option<Ridge>| {
      r.as_ref()
        .map_or(f64::NAN, |r| accuracy(r, &set_x[0].0, &labels))
    };
    rows.push(DirRow {
      eval_set: name.to_string(),
      n: set.len(),
      majority: *counts.iter().max().unwrap() as f64 / set.len() as f64,
      acc_encoder: accs[0],
      acc_random: accs[1],
      acc_raw: accs[2],
      acc_shuffled: score(&shuffled_fit),
      acc_rotated: score(&rotated_fit),
    });
  }
  rows
}

pub fn run_suite_with(
  trained: &dyn Embedder,
  random: &dyn Embedder,
  ds: &Dataset,
  split: &Split,
  norm: &Norm,
  lab: &LabelSpec,
  sets: &[(&str, &[Sample])],
) -> Suite {
  let f = Feats {
    trained,
    random,
    ds,
    norm,
  };
  Suite {
    latents: latent_probes(&f, split),
    direction: direction_probes(&f, split, lab, sets),
  }
}

/// Evaluate a frozen `trained` encoder against an untrained `random` one and raw features.
/// Both encoders must already be in inference mode, on a plain (non-autodiff) `device`.
#[allow(clippy::too_many_arguments)]
pub fn run_suite(
  trained: &Encoder,
  random: &Encoder,
  ds: &Dataset,
  data: &DeviceData,
  split: &Split,
  norm: &Norm,
  lab: &LabelSpec,
  embed: usize,
  device: &Device,
  sets: &[(&str, &[Sample])],
) -> Suite {
  let t = GridEmbedder {
    enc: trained,
    data,
    device,
    dim: embed,
  };
  let r = GridEmbedder {
    enc: random,
    data,
    device,
    dim: embed,
  };
  run_suite_with(&t, &r, ds, split, norm, lab, sets)
}

pub fn print_suite(s: &Suite) {
  if s.direction.is_empty() {
    println!("\ndirection probe: no samples");
  } else {
    println!("\ndirection probe on frozen representations (accuracy):");
    println!(
      "{:<22} {:>7} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
      "evaluated on", "n", "majority", "encoder", "random", "raw", "shuffled", "rotated"
    );
    for r in &s.direction {
      println!(
        "{:<22} {:>7} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3}",
        r.eval_set,
        r.n,
        r.majority,
        r.acc_encoder,
        r.acc_random,
        r.acc_raw,
        r.acc_shuffled,
        r.acc_rotated
      );
      for (what, acc) in [("shuffled", r.acc_shuffled), ("rotated", r.acc_rotated)] {
        if acc > r.majority + 0.02 {
          println!(
                "  warning: the {what}-label control beats the majority rate on {}: check for leakage or an overfitting probe",
                r.eval_set
              );
        }
      }
    }
  }
  if s.latents.is_empty() {
    println!("\nlatent probes: no simulator model had hidden latents to probe");
    return;
  }
  println!("\nlatent recovery (R-squared on held-out episodes):");
  println!(
    "{:<18} {:<12} {:>9} {:>9} {:>9}   fitted on",
    "model", "latent", "encoder", "random", "raw"
  );
  for r in &s.latents {
    println!(
      "{:<18} {:<12} {:>9.3} {:>9.3} {:>9.3}   {}",
      r.model, r.latent, r.r2_encoder, r.r2_random, r.r2_raw, r.fit_on
    );
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn ridge_recovers_a_linear_relation() {
    let (n, d) = (500, 3);
    let x: Vec<f32> = (0..n * d)
      .map(|i: usize| (i.wrapping_mul(2654435761usize) % 1000) as f32 / 1000.0)
      .collect();
    let y: Vec<f32> = (0..n)
      .map(|r| 2.0 * x[r * d] - 1.0 * x[r * d + 1] + 0.5)
      .collect();
    let m = Ridge::fit(&x, &y, n, d, 1, 1e-6).unwrap();
    let r = r2(&y, &m.predict(&x, n), n, 1);
    assert!(r[0] > 0.999, "r2 {}", r[0]);
  }

  #[test]
  fn r2_of_the_mean_is_zero() {
    let y = vec![1.0f32, 2.0, 3.0, 4.0];
    let p = vec![2.5f64; 4];
    assert!(r2(&y, &p, 4, 1)[0].abs() < 1e-12);
  }

  #[test]
  fn shuffle_keeps_each_episodes_class_counts_but_moves_labels() {
    let tr: Vec<Sample> = (0..40)
      .map(|i| Sample {
        ep: (i / 20) as u32,
        t: i as u32,
      })
      .collect();
    let labels: Vec<usize> = (0..40).map(|i| i % 3).collect();
    let sh = shuffled_within_episode(&tr, &labels, 5);
    assert_ne!(sh, labels);
    for e in 0..2 {
      let count = |v: &[usize], c| v[e * 20..(e + 1) * 20].iter().filter(|&&x| x == c).count();
      for c in 0..3 {
        assert_eq!(count(&sh, c), count(&labels, c));
      }
    }
  }

  #[test]
  fn rotation_keeps_counts_and_run_structure_but_moves_labels() {
    let tr: Vec<Sample> = (0..40)
      .map(|i| Sample {
        ep: (i / 20) as u32,
        t: (i % 20) as u32,
      })
      .collect();
    let labels: Vec<usize> = (0..40).map(|i| (i % 20 / 5) % 3).collect(); // runs of 5
    let rot = rotated_within_episode(&tr, &labels);
    assert_ne!(rot, labels);
    for e in 0..2 {
      let (a, b) = (&labels[e * 20..(e + 1) * 20], &rot[e * 20..(e + 1) * 20]);
      for j in 0..20 {
        assert_eq!(b[j], a[(j + 10) % 20]); // exact half-episode shift
      }
      let same = |v: &[usize]| v.windows(2).filter(|w| w[0] == w[1]).count() as i64;
      assert!((same(a) - same(b)).abs() <= 1); // only the seam can differ
    }
  }

  #[test]
  fn rotation_uses_time_order_not_input_order() {
    // the same samples listed backwards must give the same pairing of t -> label
    let fwd: Vec<Sample> = (0..8).map(|t| Sample { ep: 0, t }).collect();
    let rev: Vec<Sample> = fwd.iter().rev().copied().collect();
    let lab_f: Vec<usize> = (0..8).map(|t| t % 3).collect();
    let lab_r: Vec<usize> = rev.iter().map(|s| s.t as usize % 3).collect();
    let (rf, rr) = (
      rotated_within_episode(&fwd, &lab_f),
      rotated_within_episode(&rev, &lab_r),
    );
    for (s, l) in rev.iter().zip(&rr) {
      assert_eq!(*l, rf[s.t as usize]);
    }
  }
}
