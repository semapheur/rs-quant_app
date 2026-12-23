//! Statistics behind the stylized-facts panel. Pure functions, no I/O,
//! so they can be unit-tested natively (`cargo test -p lob-proto`).

use crate::{Candle, TradeMsg};
use std::collections::BTreeMap;

/// Close prices on a dense grid: buckets with no trades repeat the previous close.
/// `agg` must come from `aggregate(.., interval_us)`.
pub fn dense_closes(agg: &[Candle], interval_us: u64) -> Vec<f64> {
  let step = interval_us.max(1);
  let mut out = Vec::with_capacity(agg.len());
  let mut prev: Option<&Candle> = None;
  for c in agg {
    if let Some(p) = prev {
      let gap = (c.t_us.saturating_sub(p.t_us)) / step;
      for _ in 1..gap {
        out.push(p.close as f64);
      }
    }
    out.push(c.close as f64);
    prev = Some(c);
  }
  out
}

/// First differences (price changes, in ticks).
pub fn diffs(x: &[f64]) -> Vec<f64> {
  x.windows(2).map(|w| w[1] - w[0]).collect()
}

pub fn mean(x: &[f64]) -> f64 {
  if x.is_empty() {
    0.0
  } else {
    x.iter().sum::<f64>() / x.len() as f64
  }
}

/// Sample autocorrelation at lags 1..=max_lag. Empty if the series is too short.
pub fn acf(x: &[f64], max_lag: usize) -> Vec<f64> {
  let n = x.len();
  if n <= max_lag + 1 {
    return vec![];
  }
  let m = mean(x);
  let denom: f64 = x.iter().map(|v| (v - m).powi(2)).sum();
  if denom <= 0.0 {
    return vec![0.0; max_lag];
  }
  (1..=max_lag)
    .map(|k| (0..n - k).map(|i| (x[i] - m) * (x[i + k] - m)).sum::<f64>() / denom)
    .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moments {
  pub mean: f64,
  pub std: f64,
  pub excess_kurtosis: f64,
}

pub fn moments(x: &[f64]) -> Option<Moments> {
  if x.len() < 4 {
    return None;
  }
  let m = mean(x);
  let n = x.len() as f64;
  let m2 = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n;
  if m2 <= 0.0 {
    return None;
  }
  let m4 = x.iter().map(|v| (v - m).powi(4)).sum::<f64>() / n;
  Some(Moments {
    mean: m,
    std: m2.sqrt(),
    excess_kurtosis: m4 / (m2 * m2) - 3.0,
  })
}

/// Density of standardised values on [-range, range] with `bins` bins.
/// Values outside the range are ignored (but still counted in the normalisation).
pub fn std_density(x: &[f64], m: &Moments, range: f64, bins: usize) -> Vec<f64> {
  let mut counts = vec![0u64; bins];
  let width = 2.0 * range / bins as f64;
  for v in x {
    let z = (v - m.mean) / m.std;
    if z >= -range && z < range {
      counts[(((z + range) / width) as usize).min(bins - 1)] += 1; // rounding can give `bins`
    }
  }
  let n = x.len().max(1) as f64;
  counts.iter().map(|&c| c as f64 / (n * width)).collect()
}

/// One sign (+1 buy, -1 sell) per aggressive order. Fills of the same order
/// share a timestamp and side, so they are collapsed into one entry.
pub fn order_signs(trades: &[TradeMsg]) -> Vec<f64> {
  let mut out = Vec::with_capacity(trades.len());
  let mut prev: Option<(u64, bool)> = None;
  for t in trades {
    if prev == Some((t.t_us, t.buyer_initiated)) {
      continue;
    }
    prev = Some((t.t_us, t.buyer_initiated));
    out.push(if t.buyer_initiated { 1.0 } else { -1.0 });
  }
  out
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Impact {
  /// (mean |net signed volume|, mean signed price move) per volume bin
  pub points: Vec<(f64, f64)>,
  /// ln(move) = intercept + slope * ln(volume), as (slope, intercept)
  pub fit: Option<(f64, f64)>,
}

/// Aggregate price impact: over each window, net signed volume V against the
/// price change from the previous window's last trade to this window's last trade,
/// signed by V. Binned by log2|V|. The square-root law predicts slope ~0.5.
/// `trades` must be sorted by time.
pub fn impact(trades: &[TradeMsg], window_us: u64) -> Impact {
  let w = window_us.max(1);
  let mut samples: Vec<(f64, f64)> = Vec::new();
  let mut bucket: Option<u64> = None;
  let mut vol = 0.0f64;
  let mut last = 0.0f64;
  let mut prev: Option<(u64, f64)> = None; // (bucket, closing price)

  for t in trades {
    let b = t.t_us / w;
    if bucket != Some(b) {
      if let Some(cb) = bucket {
        if let Some((pb, pc)) = prev {
          if pb + 1 == cb && vol != 0.0 {
            samples.push((vol.abs(), (last - pc) * vol.signum()));
          }
        }
        prev = Some((cb, last));
      }
      bucket = Some(b);
      vol = 0.0;
    }
    let q = t.quantity as f64;
    vol += if t.buyer_initiated { q } else { -q };
    last = t.price as f64;
  }

  let mut bins: BTreeMap<i32, (f64, f64, u32)> = BTreeMap::new();
  for (v, d) in samples {
    let e = bins.entry(v.max(1.0).log2().floor() as i32).or_default();
    e.0 += v;
    e.1 += d;
    e.2 += 1;
  }
  let points: Vec<(f64, f64)> = bins
    .values()
    .filter(|b| b.2 >= 8)
    .map(|b| (b.0 / b.2 as f64, b.1 / b.2 as f64))
    .collect();

  let logs: Vec<(f64, f64)> = points
    .iter()
    .filter(|p| p.0 > 0.0 && p.1 > 0.0)
    .map(|p| (p.0.ln(), p.1.ln()))
    .collect();
  Impact {
    points,
    fit: ols(&logs),
  }
}

/// Least-squares line y = a + b x; returns (b, a).
fn ols(p: &[(f64, f64)]) -> Option<(f64, f64)> {
  if p.len() < 3 {
    return None;
  }
  let n = p.len() as f64;
  let (sx, sy) = p.iter().fold((0.0, 0.0), |a, q| (a.0 + q.0, a.1 + q.1));
  let (mx, my) = (sx / n, sy / n);
  let sxx: f64 = p.iter().map(|q| (q.0 - mx).powi(2)).sum();
  if sxx <= 0.0 {
    return None;
  }
  let sxy: f64 = p.iter().map(|q| (q.0 - mx) * (q.1 - my)).sum();
  let b = sxy / sxx;
  Some((b, my - b * mx))
}

/// Volume per bucket on the same dense grid as `dense_closes` (0 where nothing traded).
pub fn dense_volumes(agg: &[Candle], interval_us: u64) -> Vec<f64> {
  let step = interval_us.max(1);
  let mut out = Vec::with_capacity(agg.len());
  let mut prev: Option<&Candle> = None;
  for c in agg {
    if let Some(p) = prev {
      let gap = (c.t_us.saturating_sub(p.t_us)) / step;
      for _ in 1..gap {
        out.push(0.0);
      }
    }
    out.push(c.volume as f64);
    prev = Some(c);
  }
  out
}

/// Pearson correlation; None if either series is constant or there are too few points.
pub fn corr(x: &[f64], y: &[f64]) -> Option<f64> {
  let n = x.len().min(y.len());
  if n < 3 {
    return None;
  }
  let (mx, my) = (mean(&x[..n]), mean(&y[..n]));
  let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
  for i in 0..n {
    let (dx, dy) = (x[i] - mx, y[i] - my);
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  if sxx <= 0.0 || syy <= 0.0 {
    None
  } else {
    Some(sxy / (sxx * syy).sqrt())
  }
}

/// Hill estimator of the tail index from the largest `frac` of the NON-ZERO values.
/// Prices live on a tick grid, so many returns are tied; treat the result as indicative.
pub fn hill_tail_index(abs: &[f64], frac: f64) -> Option<f64> {
  let mut x: Vec<f64> = abs.iter().copied().filter(|v| *v > 0.0).collect();
  if x.len() < 50 {
    return None;
  }
  x.sort_by(|a, b| b.total_cmp(a));
  let k = ((x.len() as f64 * frac).ceil() as usize).clamp(10, x.len() - 1);
  let xk = x[k];
  let s: f64 = x[..k].iter().map(|v| (v / xk).ln()).sum();
  if s > 0.0 {
    Some(k as f64 / s)
  } else {
    None
  }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerFit {
  /// decay exponent: acf(k) ~ k^-gamma
  pub gamma: f64,
  pub r2: f64,
  pub points: usize,
}

/// Fit a power law to an autocorrelation function using only lags (1-based) whose value
/// is above `floor` (the noise level). None if fewer than 5 lags qualify.
pub fn power_law_fit(acf: &[f64], floor: f64) -> Option<PowerFit> {
  let pts: Vec<(f64, f64)> = acf
    .iter()
    .enumerate()
    .filter(|(_, r)| **r > floor.max(0.0))
    .map(|(i, r)| (((i + 1) as f64).ln(), r.ln()))
    .collect();
  if pts.len() < 5 {
    return None;
  }
  let (b, _) = ols(&pts)?;
  let n = pts.len() as f64;
  let (mx, my) = (
    pts.iter().map(|p| p.0).sum::<f64>() / n,
    pts.iter().map(|p| p.1).sum::<f64>() / n,
  );
  let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
  let syy: f64 = pts.iter().map(|p| (p.1 - my).powi(2)).sum();
  let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
  let r2 = if sxx > 0.0 && syy > 0.0 {
    sxy * sxy / (sxx * syy)
  } else {
    0.0
  };
  Some(PowerFit {
    gamma: -b,
    r2,
    points: pts.len(),
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn acf_of_alternating_series() {
    let x: Vec<f64> = (0..200)
      .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
      .collect();
    let a = acf(&x, 2);
    assert!(a[0] < -0.95);
    assert!(a[1] > 0.95);
  }

  #[test]
  fn dense_closes_fills_gaps() {
    let c = |t, close| Candle {
      t_us: t,
      open: close,
      high: close,
      low: close,
      close,
      volume: 1,
    };
    let agg = [c(0, 10), c(3_000_000, 13)];
    assert_eq!(dense_closes(&agg, 1_000_000), vec![10.0, 10.0, 10.0, 13.0]);
  }

  #[test]
  fn impact_recovers_square_root() {
    let w = 1_000_000u64;
    let mut price = 1_000_000i64;
    let mut trades = Vec::new();
    for k in 0..3000u64 {
      let v = 1 + (k * 37) % 64;
      let buy = k % 2 == 0;
      let step = (10.0 * (v as f64).sqrt()).round() as i64;
      price += if buy { step } else { -step };
      trades.push(TradeMsg {
        t_us: k * w + 1,
        price: price as u32,
        quantity: v as u32,
        buyer_initiated: buy,
      });
    }
    let e = impact(&trades, w).fit.expect("fit").0;
    assert!((0.4..0.6).contains(&e), "exponent {e}");
  }
}

#[cfg(test)]
mod more_tests {
  use super::*;

  #[test]
  fn corr_of_linear_relation_is_one() {
    let x: Vec<f64> = (0..50).map(|i| i as f64).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    assert!((corr(&x, &y).unwrap() - 1.0).abs() < 1e-9);
    assert!(corr(&x, &vec![1.0; 50]).is_none());
  }

  #[test]
  fn hill_recovers_pareto_index() {
    let n = 20_000;
    let x: Vec<f64> = (0..n)
      .map(|i| (1.0 - (i as f64 + 0.5) / n as f64).powf(-1.0 / 3.0))
      .collect();
    let a = hill_tail_index(&x, 0.05).unwrap();
    assert!((a - 3.0).abs() < 0.4, "alpha {a}");
  }

  #[test]
  fn power_law_fit_recovers_exponent() {
    let acf: Vec<f64> = (1..=50).map(|k| 0.5 * (k as f64).powf(-0.4)).collect();
    let f = power_law_fit(&acf, 0.0).unwrap();
    assert!((f.gamma - 0.4).abs() < 1e-6 && f.r2 > 0.999);
    // geometric decay is a poor power law once the noise floor cuts the tail
    let geo: Vec<f64> = (1..=50).map(|k| 0.6f64.powi(k)).collect();
    assert!(power_law_fit(&geo, 0.1).is_none());
  }
}
