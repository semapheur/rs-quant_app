//! Turn an L3 episode into a regular grid of feature rows.
//!
//! The grid is the episode's latent grid (100 ms by default). The row for grid time T
//! uses only events with t <= T: the book is rebuilt by replaying the log, and flow
//! features cover the events in (T - period, T]. Nothing after T leaks into row T.
//!
//! Four groups of columns:
//!   base      0..47   book levels, spread, top-5 imbalance, per-step flow counts, mid change
//!   flow      47..55  order-flow imbalance (OFI), rolling flow sums over 5 and 10 steps,
//!                     top-1 and top-10 imbalance, log time since the last event
//!   relative  55..63  CAUSAL per-episode z-scores of the features that drift with the regime
//!   order     63..75  order-level (L3) state at the touch: queue length, order size, age of the
//!                     queue front, cancel hazard and cancel age, new-order size (orders.rs)
//!
//! The relative columns standardise a feature against its own exponentially weighted mean and
//! variance, using only rows up to and including the current one (half-life `HALF_LIFE_STEPS`).
//! They answer "is the spread wide FOR THIS EPISODE?", which survives a volatility regime shift
//! that a single global z-score does not. They are causal on purpose: a whole-episode rank or
//! z-score would use rows after T and could not be computed live.

use lob_data::{kind, side, BookReplay, Episode};
use lob_proto::ModelKind;

use crate::orders::{Change, LevelStat, OrderTracker};

pub const LEVELS: usize = 10;
/// per side and level: price offset from mid and log quantity (4 * LEVELS),
/// then spread, top-5 imbalance, signed trade volume, trades, adds, cancels, mid change
pub const BASE_FEATURES: usize = 4 * LEVELS + 7;
pub const SPREAD_IDX: usize = 4 * LEVELS;
pub const IMBALANCE_IDX: usize = 4 * LEVELS + 1;
pub const MID_CHANGE_IDX: usize = 4 * LEVELS + 6;

// flow group
pub const FLOW_START: usize = BASE_FEATURES;
pub const OFI_IDX: usize = FLOW_START;
pub const OFI5_IDX: usize = FLOW_START + 1;
pub const OFI10_IDX: usize = FLOW_START + 2;
pub const SV5_IDX: usize = FLOW_START + 3;
pub const SV10_IDX: usize = FLOW_START + 4;
pub const IMB1_IDX: usize = FLOW_START + 5;
pub const IMB10_IDX: usize = FLOW_START + 6;
pub const GAP_IDX: usize = FLOW_START + 7;
pub const N_FLOW: usize = 8;

// relative group: one causal z-score per source column
pub const REL_START: usize = FLOW_START + N_FLOW;
pub const REL_SOURCES: [usize; 8] = [
  SPREAD_IDX,
  IMBALANCE_IDX,
  IMB1_IDX,
  IMBALANCE_IDX + 1, // signed trade volume
  IMBALANCE_IDX + 2, // trades
  IMBALANCE_IDX + 3, // adds
  IMBALANCE_IDX + 4, // cancels
  OFI_IDX,
];
// order group: individual orders behind the aggregated levels (see orders.rs)
pub const ORDER_START: usize = REL_START + REL_SOURCES.len();
pub const ORD_N_BID: usize = ORDER_START; // orders resting at the best bid
pub const ORD_N_ASK: usize = ORDER_START + 1;
pub const ORD_MEAN_BID: usize = ORDER_START + 2; // mean order size at the touch
pub const ORD_MEAN_ASK: usize = ORDER_START + 3;
pub const ORD_AGE_BID: usize = ORDER_START + 4; // wait of the order at the front of the queue
pub const ORD_AGE_ASK: usize = ORDER_START + 5;
pub const ORD_CNT_IMB: usize = ORDER_START + 6; // imbalance of order COUNTS at the touch
pub const ORD_CXL_BID: usize = ORDER_START + 7; // share of the touch cancelled this step
pub const ORD_CXL_ASK: usize = ORDER_START + 8;
pub const ORD_CXL_AGE: usize = ORDER_START + 9; // mean log age of orders cancelled this step
pub const ORD_QUICK: usize = ORDER_START + 10; // share of cancels younger than QUICK_CANCEL_US
pub const ORD_ADD_SIZE: usize = ORDER_START + 11; // mean log size of orders added this step
pub const N_ORDER: usize = 12;
pub const N_FEATURES: usize = ORDER_START + N_ORDER;
/// a cancel of an order younger than this counts as "quick" (1 s)
pub const QUICK_CANCEL_US: u64 = 1_000_000;
/// memory of the per-episode statistics, in grid steps (300 steps = 30 s on the 100 ms grid)
pub const HALF_LIFE_STEPS: f64 = 300.0;

/// Rolling-sum columns and how many steps each one sums (the current step included).
pub const ROLLING: [(usize, usize); 4] =
  [(OFI5_IDX, 5), (OFI10_IDX, 10), (SV5_IDX, 5), (SV10_IDX, 10)];

/// Columns the masked objectives score: everything that is not a function of other columns.
pub fn is_target(c: usize) -> bool {
  !ROLLING.iter().any(|&(i, _)| i == c) && !(REL_START..ORDER_START).contains(&c)
}

/// Which parts of `build` run. `lob-ml profile` switches them on one by one to price each.
#[derive(Clone, Copy, Debug)]
pub struct Stages {
  pub ofi: bool,
  pub tracker: bool,
  pub rows: bool,
}

impl Stages {
  pub const ALL: Stages = Stages {
    ofi: true,
    tracker: true,
    rows: true,
  };
}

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

/// Signed log scaling: sign(x) * ln(1 + |x|) / 5
fn slog(x: f64) -> f32 {
  if x == 0.0 {
    0.0
  } else {
    ln1p(x.abs()) * x.signum() as f32 / 5.0
  }
}

/// Best bid and ask as (price, quantity); None while a side is empty.
#[derive(Clone, Copy, Default)]
struct Top {
  bid: Option<(f64, f64)>,
  ask: Option<(f64, f64)>,
}

fn top(rp: &mut BookReplay) -> Top {
  let one = |s| rp.depth(s, 1).first().map(|x| (x.0 as f64, x.1.qty as f64));
  let (bid, ask) = (one(side::BID), one(side::ASK));
  Top { bid, ask }
}

/// Order-flow imbalance of one event (Cont, Kukanov and Stoikov): the change in resting
/// size at the best bid minus the change at the best ask, with price moves counted as the
/// whole new or old level. Positive = buying pressure.
fn ofi(old: &Top, new: &Top) -> f64 {
  let bid = match (old.bid, new.bid) {
    (None, None) => 0.0,
    (None, Some((_, q))) => q,
    (Some((_, q)), None) => -q,
    (Some((po, qo)), Some((pn, qn))) => {
      if pn > po {
        qn
      } else if pn == po {
        qn - qo
      } else {
        -qo
      }
    }
  };
  let ask = match (old.ask, new.ask) {
    (None, None) => 0.0,
    (None, Some((_, q))) => -q,
    (Some((_, q)), None) => q,
    (Some((po, qo)), Some((pn, qn))) => {
      if pn < po {
        -qn
      } else if pn == po {
        -(qn - qo)
      } else {
        qo
      }
    }
  };
  bid + ask
}

/// Sum of the last `k` entries.
fn tail_sum(v: &[f64], k: usize) -> f64 {
  v[v.len().saturating_sub(k)..].iter().sum()
}

/// Order-level events of one grid step.
#[derive(Default)]
struct OrderFlow {
  adds: f64,
  add_ln: f64,
  cancels: f64,
  cancel_age_ln: f64,
  quick: f64,
  /// quantity cancelled at the price that was the best bid / ask when the step began
  touch_bid: f64,
  touch_ask: f64,
}

impl OrderFlow {
  fn note(&mut self, c: Change, start: &Top) {
    match c {
      Change::Add { qty } => {
        self.adds += 1.0;
        self.add_ln += ln1p(qty as f64) as f64;
      }
      Change::Cancel {
        side: s,
        price,
        qty,
        age_us,
      } => {
        self.cancels += 1.0;
        self.cancel_age_ln += ln1p(age_us as f64 / 1000.0) as f64;
        if age_us < QUICK_CANCEL_US {
          self.quick += 1.0;
        }
        let at = |q: Option<(f64, f64)>| q.is_some_and(|(p, _)| p as u32 == price);
        if s == side::BID && at(start.bid) {
          self.touch_bid += qty as f64;
        } else if s == side::ASK && at(start.ask) {
          self.touch_ask += qty as f64;
        }
      }
      Change::None => {}
    }
  }
}

/// [queue length, mean order size, wait of the queue front] for one side of the touch.
fn touch_cols(s: Option<LevelStat>, book_qty: f64, t_us: u64) -> [f32; 3] {
  match s {
    Some(s) if s.n > 0 => [
      ln1p(s.n as f64) / 3.0,
      ln1p(book_qty / s.n as f64) / 5.0,
      ln1p(t_us.saturating_sub(s.oldest_us) as f64 / 1000.0) / 10.0,
    ],
    _ => [0.0; 3],
  }
}

/// Exponentially weighted mean and variance with bias correction, used causally.
struct Ewm {
  decay: f64,
  w: f64,
  m: f64,
  sq: f64,
  n: u32,
}

impl Ewm {
  fn new(half_life: f64) -> Self {
    Self {
      decay: 0.5f64.powf(1.0 / half_life),
      w: 0.0,
      m: 0.0,
      sq: 0.0,
      n: 0,
    }
  }

  /// z-score of `x` against the statistics INCLUDING `x`; 0 for the first 30 values.
  fn z(&mut self, x: f64) -> f32 {
    self.w = self.decay * self.w + 1.0;
    self.m = self.decay * self.m + x;
    self.sq = self.decay * self.sq + x * x;
    self.n += 1;
    if self.n < 30 {
      return 0.0;
    }
    let mean = self.m / self.w;
    let std = (self.sq / self.w - mean * mean).max(0.0).sqrt().max(1e-3);
    (((x - mean) / std).clamp(-10.0, 10.0) / 3.0) as f32
  }
}

pub fn build(name: String, ep: &Episode) -> EpisodeData {
  build_with(name, ep, Stages::ALL)
}

/// `build` with parts switched off, for timing. With any part off the result is incomplete:
/// never train on it.
pub fn build_with(name: String, ep: &Episode, st: Stages) -> EpisodeData {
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
  let mut tracker = OrderTracker::default();
  let mut next_event = 0usize;
  let mut prev_mid = f64::NAN;
  let mut prev_top = Top::default();
  let mut last_event_us: Option<u64> = None;
  let (mut sv_hist, mut ofi_hist): (Vec<f64>, Vec<f64>) =
    (Vec::with_capacity(steps), Vec::with_capacity(steps));
  let mut ewms: Vec<Ewm> = REL_SOURCES
    .iter()
    .map(|_| Ewm::new(HALF_LIFE_STEPS))
    .collect();

  for i in 0..steps {
    let t = i as u64 * period;
    // the touch as the step begins: cancel hazards are measured against it
    let start = prev_top;
    let mut oc = OrderFlow::default();
    let (mut signed_vol, mut n_trades, mut n_adds, mut n_cancels) = (0.0f64, 0u32, 0u32, 0u32);
    let mut ofi_step = 0.0f64;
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
      if st.tracker {
        oc.note(tracker.apply(r), &start);
      }
      if st.ofi {
        // one top-of-book lookup per event: the cost of exact order-flow imbalance
        let now = top(&mut rp);
        ofi_step += ofi(&prev_top, &now);
        prev_top = now;
      }
      last_event_us = Some(r.t_us);
      next_event += 1;
    }
    if !st.rows {
      continue; // timing only: skip the row construction
    }
    sv_hist.push(signed_vol);
    ofi_hist.push(ofi_step);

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
      let (q1b, q1a) = (b.1.qty as f64, a.1.qty as f64);
      row[IMB1_IDX] = ((q1b - q1a) / (q1b + q1a).max(1.0)) as f32;
      let sb10: f64 = bids.iter().map(|x| x.1.qty as f64).sum();
      let sa10: f64 = asks.iter().map(|x| x.1.qty as f64).sum();
      row[IMB10_IDX] = ((sb10 - sa10) / (sb10 + sa10).max(1.0)) as f32;
      if prev_mid.is_finite() {
        row[MID_CHANGE_IDX] = ((md - prev_mid).clamp(-10.0, 10.0) / 10.0) as f32;
      }

      // order group, state part: the queue behind the best bid and ask
      let nb = tracker.at(side::BID, b.0 as u32);
      let na = tracker.at(side::ASK, a.0 as u32);
      let (tb, ta) = (touch_cols(nb, q1b, t), touch_cols(na, q1a, t));
      row[ORD_N_BID] = tb[0];
      row[ORD_MEAN_BID] = tb[1];
      row[ORD_AGE_BID] = tb[2];
      row[ORD_N_ASK] = ta[0];
      row[ORD_MEAN_ASK] = ta[1];
      row[ORD_AGE_ASK] = ta[2];
      let (cb, ca) = (
        nb.map_or(0.0, |s| s.n as f64),
        na.map_or(0.0, |s| s.n as f64),
      );
      row[ORD_CNT_IMB] = ((cb - ca) / (cb + ca).max(1.0)) as f32;
    }
    prev_mid = mid[i];
    row[IMBALANCE_IDX + 1] = slog(signed_vol);
    row[IMBALANCE_IDX + 2] = ln1p(n_trades as f64) / 3.0;
    row[IMBALANCE_IDX + 3] = ln1p(n_adds as f64) / 3.0;
    row[IMBALANCE_IDX + 4] = ln1p(n_cancels as f64) / 3.0;

    // flow group: this step and rolling sums over the last 5 and 10 steps (all <= T)
    row[OFI_IDX] = slog(ofi_step);
    row[OFI5_IDX] = slog(tail_sum(&ofi_hist, 5));
    row[OFI10_IDX] = slog(tail_sum(&ofi_hist, 10));
    row[SV5_IDX] = slog(tail_sum(&sv_hist, 5));
    row[SV10_IDX] = slog(tail_sum(&sv_hist, 10));
    let gap_ms = (t - last_event_us.unwrap_or(0).min(t)) as f64 / 1000.0;
    row[GAP_IDX] = ln1p(gap_ms) / 5.0;

    // relative group: causal per-episode z-scores
    for (k, &src) in REL_SOURCES.iter().enumerate() {
      row[REL_START + k] = ewms[k].z(row[src] as f64);
    }

    // order group, flow part (all events <= T)
    let hazard = |cancelled: f64, q: Option<(f64, f64)>| {
      q.map_or(0.0, |(_, q0)| (cancelled / q0.max(1.0)).clamp(0.0, 1.0)) as f32
    };
    row[ORD_CXL_BID] = hazard(oc.touch_bid, start.bid);
    row[ORD_CXL_ASK] = hazard(oc.touch_ask, start.ask);
    if oc.cancels > 0.0 {
      row[ORD_CXL_AGE] = (oc.cancel_age_ln / oc.cancels / 10.0) as f32;
      row[ORD_QUICK] = (oc.quick / oc.cancels) as f32;
    }
    if oc.adds > 0.0 {
      row[ORD_ADD_SIZE] = (oc.add_ln / oc.adds / 5.0) as f32;
    }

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

/// How well the order tracker agrees with the book: (checks, disagreements), comparing the
/// resting size at the best bid and ask after every grid step. Should be (n, 0); anything
/// else means the record semantics in orders.rs are not those of this data.
pub fn order_agreement(ep: &Episode) -> (u64, u64) {
  let period = ep.manifest.latent_period_us.max(1);
  let steps = (ep.manifest.latent_rows as usize).min(ep.latents.len() / ep.cols());
  let (mut rp, mut tracker) = (BookReplay::new(), OrderTracker::default());
  let (mut next, mut checks, mut bad) = (0usize, 0u64, 0u64);
  for i in 0..steps {
    let t = i as u64 * period;
    while next < ep.events.len() && ep.events[next].t_us <= t {
      rp.apply(&ep.events[next]);
      tracker.apply(&ep.events[next]);
      next += 1;
    }
    for s in [side::BID, side::ASK] {
      if let Some((p, l)) = rp.depth(s, 1).first() {
        checks += 1;
        if tracker.qty_at(s, *p as u32) != l.qty as u64 {
          bad += 1;
        }
      }
    }
  }
  (checks, bad)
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

  fn episode(events: Vec<Rec>, steps: usize) -> Episode {
    let manifest = Manifest {
      format_version: FORMAT_VERSION,
      generator_version: "test".into(),
      episode: 0,
      seed: 0,
      config: ModelConfig::default(),
      warmup_s: 0.0,
      duration_s: 0.1 * steps as f64,
      max_price: 1000,
      start_mid: 100,
      n_events: events.len() as u64,
      n_trades: 0,
      n_orders: events.len() as u64,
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
    Episode {
      manifest,
      events,
      latents,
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
    let d = build("t".into(), &episode(events, 3));

    assert_eq!(d.hidden_names, vec!["fund".to_string()]);
    assert_eq!(d.hidden, vec![0.0, 1.0, 2.0]);
    let spread = |i: usize| d.feats[i * N_FEATURES + SPREAD_IDX] * 10.0;
    assert_eq!(spread(0), 0.0); // book empty at t = 0 (events start at 10 ms but the grid starts at 0)
    assert!((spread(1) - 2.0).abs() < 1e-5); // bid 100, ask 102
    assert!((spread(2) - 1.0).abs() < 1e-5); // the 150 ms ask is visible now
    assert!(d.mid[0].is_nan() && d.mid[1] == 101.0 && d.mid[2] == 100.5);
  }

  /// Changing events after step 1 must not change rows 0 and 1 in ANY column, including the
  /// rolling sums and the per-episode z-scores.
  #[test]
  fn no_column_depends_on_later_events() {
    let head = vec![
      rec(10_000, kind::ADD, 1, 0, side::BID, 100, 5),
      rec(20_000, kind::ADD, 2, 0, side::ASK, 102, 5),
      rec(130_000, kind::ADD, 4, 0, side::BID, 100, 3),
    ];
    let mut a = head.clone();
    a.push(rec(250_000, kind::ADD, 3, 0, side::ASK, 101, 5));
    let mut b = head;
    b.push(rec(250_000, kind::CANCEL, 1, 0, side::BID, 100, 5));
    let (da, db) = (
      build("a".into(), &episode(a, 4)),
      build("b".into(), &episode(b, 4)),
    );
    assert_eq!(&da.feats[..2 * N_FEATURES], &db.feats[..2 * N_FEATURES]);
    assert_ne!(&da.feats[3 * N_FEATURES..], &db.feats[3 * N_FEATURES..]);
  }

  #[test]
  fn ofi_signs_follow_the_book() {
    let t = |bid: Option<(f64, f64)>, ask: Option<(f64, f64)>| Top { bid, ask };
    let base = t(Some((100.0, 5.0)), Some((102.0, 5.0)));
    assert_eq!(ofi(&base, &t(Some((100.0, 8.0)), Some((102.0, 5.0)))), 3.0); // bid grows
    assert_eq!(ofi(&base, &t(Some((100.0, 5.0)), Some((102.0, 9.0)))), -4.0); // ask grows
    assert_eq!(ofi(&base, &t(Some((101.0, 2.0)), Some((102.0, 5.0)))), 2.0); // bid improves
    assert_eq!(ofi(&base, &t(Some((100.0, 5.0)), Some((101.0, 3.0)))), -3.0); // ask improves
    assert_eq!(ofi(&base, &t(Some((99.0, 7.0)), Some((102.0, 5.0)))), -5.0); // bid retreats
  }

  #[test]
  fn ewm_z_is_zero_for_a_constant_and_reacts_to_a_jump() {
    let mut e = Ewm::new(300.0);
    assert!((0..100).all(|_| e.z(1.0).abs() < 1e-6));
    assert!(e.z(1.5) > 1.0);
  }

  #[test]
  fn order_columns_see_the_queue_and_the_cancels() {
    let events = vec![
      rec(10_000, kind::ADD, 1, 0, side::BID, 100, 5),
      rec(20_000, kind::ADD, 2, 0, side::BID, 100, 3),
      rec(30_000, kind::ADD, 3, 0, side::ASK, 102, 5),
      rec(130_000, kind::CANCEL, 1, 0, side::BID, 100, 5),
    ];
    let d = build("t".into(), &episode(events, 3));
    let at = |i: usize, c: usize| d.feats[i * N_FEATURES + c];
    let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    // 100 ms: two bids (8 in total) and one ask
    near(at(1, ORD_N_BID), ln1p(2.0) / 3.0);
    near(at(1, ORD_N_ASK), ln1p(1.0) / 3.0);
    near(at(1, ORD_MEAN_BID), ln1p(4.0) / 5.0);
    near(at(1, ORD_AGE_BID), ln1p(90.0) / 10.0);
    near(at(1, ORD_AGE_ASK), ln1p(70.0) / 10.0);
    near(at(1, ORD_CNT_IMB), 1.0 / 3.0);
    near(
      at(1, ORD_ADD_SIZE),
      (ln1p(5.0) + ln1p(3.0) + ln1p(5.0)) / 3.0 / 5.0,
    );
    assert_eq!((at(1, ORD_CXL_BID), at(1, ORD_QUICK)), (0.0, 0.0));
    // 200 ms: the older bid was cancelled after 120 ms, 5 of the 8 resting at the touch
    near(at(2, ORD_N_BID), ln1p(1.0) / 3.0);
    near(at(2, ORD_MEAN_BID), ln1p(3.0) / 5.0);
    near(at(2, ORD_AGE_BID), ln1p(180.0) / 10.0);
    near(at(2, ORD_CXL_BID), 5.0 / 8.0);
    near(at(2, ORD_CXL_AGE), ln1p(120.0) / 10.0);
    near(at(2, ORD_QUICK), 1.0);
    assert_eq!(at(2, ORD_ADD_SIZE), 0.0);
    // nothing before the first event
    assert!((ORDER_START..N_FEATURES).all(|c| at(0, c) == 0.0));
  }
}
