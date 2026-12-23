use crate::metrics::EpisodeMetrics;
use std::{collections::BTreeMap, fmt::Write};

/// KL divergence between 3-event words and their time reversals.
fn irreversibility(s: &[u8]) -> f64 {
  let mut c = [0.5f64; 216];
  for w in s.windows(3) {
    c[w[0] as usize * 36 + w[1] as usize * 6 + w[2] as usize] += 1.0;
  }
  let n: f64 = c.iter().sum();
  (0..216)
    .map(|i| {
      let rev = (i % 6) * 36 + (i / 6 % 6) * 6 + i / 36;
      c[i] / n * (c[i] / c[rev]).ln()
    })
    .sum()
}

/// What event order adds beyond the mix of events in each 30-event block.
pub fn ordering_increment(s: &[u8]) -> f64 {
  let mut shuffled = s.to_vec();
  let mut x = 0x9E37_79B9_7F4A_7C15u64;
  for block in shuffled.chunks_mut(30) {
    for i in (1..block.len()).rev() {
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      block.swap(i, (x % (i as u64 + 1)) as usize);
    }
  }
  irreversibility(s) - irreversibility(&shuffled)
}

/// Slope of ln(mean impact) on ln(mean size), over log2 size bins.
fn impact_slope(pairs: &[(f64, f64)]) -> Option<(f64, usize)> {
  let mut bins: BTreeMap<i32, (f64, f64, f64)> = BTreeMap::new();
  for &(q, i) in pairs.iter().filter(|p| p.0 > 0.0) {
    let b = bins.entry(q.log2().floor() as i32).or_default();
    *b = (b.0 + q, b.1 + i, b.2 + 1.0);
  }
  let pts: Vec<(f64, f64)> = bins
    .values()
    .filter(|b| b.2 >= 30.0 && b.1 > 0.0)
    .map(|b| ((b.0 / b.2).ln(), (b.1 / b.2).ln()))
    .collect();
  if pts.len() < 3 {
    return None;
  }
  let n = pts.len() as f64;
  let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
  let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
  let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
  let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
  Some((sxy / sxx, pts.len()))
}

/// Wasserstein-1 distance, in units of the reference standard deviation.
fn w1(mut a: Vec<f64>, mut b: Vec<f64>) -> f64 {
  if a.is_empty() || b.is_empty() {
    return f64::NAN;
  }
  a.sort_by(|x, y| x.total_cmp(y));
  b.sort_by(|x, y| x.total_cmp(y));
  let at = |v: &[f64], i: usize| v[((i as f64 + 0.5) / 200.0 * v.len() as f64) as usize];
  let mean = b.iter().sum::<f64>() / b.len() as f64;
  let sd = (b.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / b.len() as f64).sqrt();
  (0..200).map(|i| (at(&a, i) - at(&b, i)).abs()).sum::<f64>() / 200.0 / sd.max(1e-9)
}

pub fn section(eps: &[EpisodeMetrics], real: Option<&[EpisodeMetrics]>) -> String {
  let mut s = String::from("\n## Realism\n");
  let mut models: Vec<&str> = eps.iter().map(|e| e.model.as_str()).collect();
  models.sort();
  models.dedup();
  for m in models {
    let group = || eps.iter().filter(move |e| e.model == m);
    let pairs: Vec<(f64, f64)> = group().flat_map(|e| e.parents.iter().copied()).collect();
    let _ = writeln!(s, "\n### {m}\n");
    match impact_slope(&pairs) {
      Some((g, bins)) => {
        let _ = writeln!(
          s,
          "- Parent-order impact exponent: {g:.2} ({bins} size bins)"
        );
      }
      None => s.push_str("- Parent-order impact: not enough data\n"),
    }
    let Some(real) = real else { continue };
    for (k, name) in [
      "spread",
      "touch quantity",
      "trade size",
      "log inter-event time",
    ]
    .iter()
    .enumerate()
    {
      let take = |it: &mut dyn Iterator<Item = &EpisodeMetrics>| -> Vec<f64> {
        it.flat_map(|e| e.dists[k].iter().copied()).collect()
      };
      let d = w1(take(&mut group()), take(&mut real.iter()));
      let floor = w1(
        take(&mut real.iter().step_by(2)),
        take(&mut real.iter().skip(1).step_by(2)),
      );
      let _ = writeln!(s, "- {name}: distance {d:.3} (real vs real {floor:.3})");
    }
  }
  s
}
