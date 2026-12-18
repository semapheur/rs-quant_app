//! Turn an L3 episode into a regular grid of feature rows.
//!
//! The grid is the episode's latent grid (100 ms by default). The row for grid time T
//! uses only events with t <= T: the book is rebuilt by replaying the log, and flow
//! features cover the events in (T - period, T]. Nothing after T leaks into row T.

use lob_data::{kind, side, BookReplay, Episode};
use lob_proto::ModelKind;

pub const LEVELS: usize = 10;
/// per side and level: price offset from mid and log quantity (4 * LEVELS),
/// then spread, top-5 imbalance, signed trade volume, trades, adds, cancels, mid change
pub const N_FEATURES: usize = 4 * LEVELS + 7;
pub const SPREAD_IDX: usize = 4 * LEVELS;
pub const IMBALANCE_IDX: usize = 4 * LEVELS + 1;

pub struct EpisodeData {
  pub name: String,
  pub kind: ModelKind,
  pub steps: usize,
  pub warmup_steps: usize,
  /// steps x N_FEATURES, row-major
  pub feats: Vec<f32>,
  /// mid price in ticks per step; NaN while a side of the book is empty
  pub mid: Vec<f64>,
  /// hidden simulator state (ground truth, never a model input)
  pub hidden_names: Vec<String>,
  /// steps x hidden_names.len()
  pub hidden: Vec<f32>,
}

fn ln1p(x: f64) -> f32 {
  (1.0 + x).ln() as f32
}

pub fn build(name: String, ep: &Episode) -> EpisodeData {
  let m = &ep.manifest;
  let period = m.latent_period_us.max(1);
  let steps = (m.latent_rows as usize).min(ep.latents.len() / ep.cols());
  let warmup_steps = ep.warmup_us().div_ceil(period) as usize;

  let hidden_cols: Vec<usize> = m
    .latent_names
    .iter()
    .enumerate()
    .filter(|(_, n)| !n.starts_with("obs_"))
    .map(|(i, _)| i + 1) // column 0 is time
    .collect();
  let hidden_names: Vec<String> = hidden_cols
    .iter()
    .map(|&c| m.latent_names[c - 1].clone())
    .collect();

  let mut feats = vec![0f32; steps * N_FEATURES];
  let mut mid = vec![f64::NAN; steps];
  let mut hidden = Vec::with_capacity(steps * hidden_cols.len());
  let mut rp = BookReplay::new();
  let mut next_event = 0usize;
  let mut prev_mid = f64::NAN;

  for i in 0..steps {
    let t = i as u64 * period;
    let (mut signed_vol, mut n_trades, mut n_adds, mut n_cancels) = (0.0f64, 0u32, 0u32, 0u32);
    while next_event < ep.events.len() && ep.events[next_event].t_us <= t {
      let r = &ep.events[next_event];
      match r.kind {
        kind::TRADE => {
          n_trades += 1;
          signed_vol += if r.side == side::BID {
            r.qty as f64
          } else {
            -(r.qty as f64)
          };
        }
        kind::ADD => n_adds += 1,
        kind::CANCEL => n_cancels += 1,
        _ => {}
      }
      rp.apply(r);
      next_event += 1;
    }

    let row = &mut feats[i * N_FEATURES..(i + 1) * N_FEATURES];
    let bids = rp.depth(side::BID, LEVELS);
    let asks = rp.depth(side::ASK, LEVELS);
    if let (Some(b), Some(a)) = (bids.first(), asks.first()) {
      let md = (b.0 as f64 + a.0 as f64) * 0.5;
      mid[i] = md;
      for (k, (p, l)) in bids.iter().enumerate() {
        row[2 * k] = ((md - *p as f64) / 10.0) as f32;
        row[2 * k + 1] = ln1p(l.qty as f64) / 5.0;
      }
      for (k, (p, l)) in asks.iter().enumerate() {
        row[2 * LEVELS + 2 * k] = ((*p as f64 - md) / 10.0) as f32;
        row[2 * LEVELS + 2 * k + 1] = ln1p(l.qty as f64) / 5.0;
      }
      row[SPREAD_IDX] = ((a.0 as f64 - b.0 as f64) / 10.0) as f32;
      let sb: f64 = bids.iter().take(5).map(|x| x.1.qty as f64).sum();
      let sa: f64 = asks.iter().take(5).map(|x| x.1.qty as f64).sum();
      row[IMBALANCE_IDX] = ((sb - sa) / (sb + sa).max(1.0)) as f32;
      if prev_mid.is_finite() {
        row[N_FEATURES - 1] = ((md - prev_mid).clamp(-10.0, 10.0) / 10.0) as f32;
      }
    }
    prev_mid = mid[i];
    let sv = ln1p(signed_vol.abs()) * signed_vol.signum() as f32 / 5.0;
    row[IMBALANCE_IDX + 1] = if signed_vol == 0.0 { 0.0 } else { sv };
    row[IMBALANCE_IDX + 2] = ln1p(n_trades as f64) / 3.0;
    row[IMBALANCE_IDX + 3] = ln1p(n_adds as f64) / 3.0;
    row[IMBALANCE_IDX + 4] = ln1p(n_cancels as f64) / 3.0;

    let lat = ep.latent_row(i);
    hidden.extend(hidden_cols.iter().map(|&c| lat[c] as f32));
  }

  EpisodeData {
    name,
    kind: m.config.kind,
    steps,
    warmup_steps,
    feats,
    mid,
    hidden_names,
    hidden,
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use lob_data::{Health, Manifest, Rec, FORMAT_VERSION};
  use lob_proto::ModelConfig;

  fn rec(t_us: u64, kind: u8, id: u32, aux: u32, side: u8, price: u32, qty: u32) -> Rec {
    Rec {
      t_us,
      id,
      aux,
      price,
      qty,
      kind,
      side,
      _pad: [0; 6],
    }
  }

  /// Row T must not see events after T: an ask added at 150 ms shows up in the
  /// 200 ms row, not the 100 ms row.
  #[test]
  fn rows_do_not_see_the_future() {
    let events = vec![
      rec(10_000, kind::ADD, 1, 0, side::BID, 100, 5),
      rec(20_000, kind::ADD, 2, 0, side::ASK, 102, 5),
      rec(150_000, kind::ADD, 3, 0, side::ASK, 101, 5),
    ];
    let steps = 3;
    let manifest = Manifest {
      format_version: FORMAT_VERSION,
      generator_version: "test".into(),
      episode: 0,
      seed: 0,
      config: ModelConfig::default(),
      warmup_s: 0.0,
      duration_s: 0.3,
      max_price: 1000,
      start_mid: 100,
      n_events: 3,
      n_trades: 0,
      n_orders: 3,
      latent_period_us: 100_000,
      latent_names: vec!["obs_mid".into(), "fund".into()],
      latent_rows: steps as u64,
      health: Health {
        ok: true,
        issues: vec![],
      },
    };
    // columns: time, obs_mid, fund
    let latents: Vec<f64> = (0..steps)
      .flat_map(|i| [i as f64 * 0.1, 0.0, i as f64])
      .collect();
    let ep = Episode {
      manifest,
      events,
      latents,
    };
    let d = build("t".into(), &ep);

    assert_eq!(d.hidden_names, vec!["fund".to_string()]);
    assert_eq!(d.hidden, vec![0.0, 1.0, 2.0]);
    let spread = |i: usize| d.feats[i * N_FEATURES + SPREAD_IDX] * 10.0;
    assert_eq!(spread(0), 0.0); // book empty at t = 0 (events start at 10 ms but the grid starts at 0)
    assert!((spread(1) - 2.0).abs() < 1e-5); // bid 100, ask 102
    assert!((spread(2) - 1.0).abs() < 1e-5); // the 150 ms ask is visible now
    assert!(d.mid[0].is_nan() && d.mid[1] == 101.0 && d.mid[2] == 100.5);
  }
}
