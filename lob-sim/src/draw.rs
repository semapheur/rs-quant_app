use lob_core::Side;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::f64::consts::TAU;

pub struct Draw(ChaCha8Rng);

impl Draw {
  pub fn new(seed: u64) -> Self {
    Self(ChaCha8Rng::seed_from_u64(seed))
  }

  /// Uniform in [0, 1)
  pub fn uni(&mut self) -> f64 {
    self.0.random::<f64>()
  }

  pub fn raw(&mut self) -> u64 {
    self.0.random::<u64>()
  }

  /// Exponential with the given rate (mean 1 / rate)
  pub fn exp(&mut self, rate: f64) -> f64 {
    -(1.0 - self.uni()).ln() / rate
  }

  pub fn normal(&mut self) -> f64 {
    let u1 = 1.0 - self.uni();
    let u2 = self.uni();
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
  }

  pub fn coin(&mut self) -> Side {
    if self.0.random::<bool>() {
      Side::Bid
    } else {
      Side::Ask
    }
  }

  /// Index chosen with probability proportional to `w` (which sums to `total`).
  pub fn pick(&mut self, w: &[f64], total: f64) -> usize {
    let mut u = self.uni() * total;
    for (i, x) in w.iter().enumerate() {
      if u < *x {
        return i;
      }
      u -= x;
    }
    w.len() - 1
  }
}
