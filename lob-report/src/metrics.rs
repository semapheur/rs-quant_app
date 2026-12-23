//! Per-episode statistics, computed from the L3 log and the latent grid.
//! Only data after the warm-up counts. A statistic that cannot be computed
//! (too little data) is simply absent from `scalars`.

use lob_data::{kind, side, BookReplay, Episode};
use lob_proto::{aggregate, stats, Candle, TradeMsg, BASE_US};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

pub const BOOK_LEVELS: usize = 20;

#[derive(Clone, Copy)]
pub struct Opts {
  pub interval_us: u64,
  pub lags: usize,
  pub flow_lags: usize,
}

#[derive(Serialize, Clone)]
pub struct EpisodeMetrics {
  pub episode: u64,
  pub model: String,
  pub seed: u64,
  pub generated_ok: bool,
  pub issues: Vec<String>,
  pub scalars: BTreeMap<String, f64>,
  /// average resting quantity at 0..BOOK_LEVELS ticks from the touch
  pub book_shape: Vec<f64>,
  pub config: BTreeMap<String, f64>,
  #[serde(skip)]
  pub parents: Vec<(f64, f64)>, // (size / episode volume, signed move / return std)
  #[serde(skip)]
  pub dists: [Vec<f64>; 4],
}

fn put(sc: &mut BTreeMap<String, f64>, k: &str, v: f64) {
  if v.is_finite() {
    sc.insert(k.to_string(), v);
  }
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
  if v.is_empty() {
    return f64::NAN;
  }
  v.sort_by(|a, b| a.total_cmp(b));
  v[((v.len() - 1) as f64 * q).round() as usize]
}

fn mean(v: &[f64]) -> f64 {
  stats::mean(v)
}

fn base_candles(trades: &[TradeMsg]) -> Vec<Candle> {
  let mut out: Vec<Candle> = Vec::new();
  for t in trades {
    let b = t.t_us / BASE_US * BASE_US;
    match out.last_mut() {
      Some(c) if c.t_us == b => c.add_trade(t.price, t.quantity),
      _ => out.push(Candle::new(b, t.price, t.quantity)),
    }
  }
  out
}

/// Book statistics sampled on the latent grid while replaying the log.
#[derive(Default)]
struct BookAcc {
  spreads: Vec<f64>,
  q_orders: Vec<f64>,
  q_qty: Vec<f64>,
  shape: [f64; BOOK_LEVELS],
  n: u64,
  empty: u64,
}

impl BookAcc {
  fn sample(&mut self, rp: &BookReplay) {
    match (rp.best_bid(), rp.best_ask()) {
      (Some((bb, lb)), Some((ba, la))) => {
        self.spreads.push(ba as f64 - bb as f64);
        self.q_orders.extend([lb.orders as f64, la.orders as f64]);
        self.q_qty.extend([lb.qty as f64, la.qty as f64]);
        for (p, l) in rp.depth(side::BID, BOOK_LEVELS) {
          let d = bb.saturating_sub(p) as usize;
          if d < BOOK_LEVELS {
            self.shape[d] += 0.5 * l.qty as f64;
          }
        }
        for (p, l) in rp.depth(side::ASK, BOOK_LEVELS) {
          let d = p.saturating_sub(ba) as usize;
          if d < BOOK_LEVELS {
            self.shape[d] += 0.5 * l.qty as f64;
          }
        }
        self.n += 1;
      }
      _ => self.empty += 1,
    }
  }
}

pub fn compute(ep: &Episode, parents: &HashMap<u32, u64>, o: &Opts) -> EpisodeMetrics {
  let m = &ep.manifest;
  let warm = ep.warmup_us();
  let mut sc: BTreeMap<String, f64> = BTreeMap::new();

  // ---- activity ---------------------------------------------------------
  let (mut adds, mut cancels) = (0u64, 0u64);
  let mut trades: Vec<TradeMsg> = Vec::new();
  for r in ep.events.iter().filter(|r| r.t_us >= warm) {
    match r.kind {
      kind::ADD => adds += 1,
      kind::CANCEL => cancels += 1,
      kind::TRADE => trades.push(TradeMsg {
        t_us: r.t_us,
        price: r.price,
        quantity: r.qty,
        buyer_initiated: r.side == side::BID,
      }),
      _ => {}
    }
  }
  let dur = m.duration_s.max(1e-9);
  put(&mut sc, "trade_rate", trades.len() as f64 / dur);
  put(
    &mut sc,
    "event_rate",
    (adds + cancels + trades.len() as u64) as f64 / dur,
  );
  if !trades.is_empty() {
    put(
      &mut sc,
      "order_to_trade",
      (adds + cancels) as f64 / trades.len() as f64,
    );
    put(
      &mut sc,
      "buy_frac",
      trades.iter().filter(|t| t.buyer_initiated).count() as f64 / trades.len() as f64,
    );
    put(
      &mut sc,
      "mean_trade_size",
      trades.iter().map(|t| t.quantity as f64).sum::<f64>() / trades.len() as f64,
    );
  }
  if adds > 0 {
    put(&mut sc, "cancel_per_add", cancels as f64 / adds as f64);
  }

  // ---- returns ----------------------------------------------------------
  let agg = aggregate(&base_candles(&trades), o.interval_us);
  let closes = stats::dense_closes(&agg, o.interval_us);
  let vols = stats::dense_volumes(&agg, o.interval_us);
  let rets = stats::diffs(&closes);
  let abs: Vec<f64> = rets.iter().map(|r| r.abs()).collect();
  put(&mut sc, "n_returns", rets.len() as f64);
  if let (Some(lo), Some(hi)) = (
    closes.iter().copied().reduce(f64::min),
    closes.iter().copied().reduce(f64::max),
  ) {
    put(&mut sc, "price_range_ticks", hi - lo);
  }
  if let Some(mo) = stats::moments(&rets) {
    put(&mut sc, "ret_std", mo.std);
    put(
      &mut sc,
      "ret_std_per_sqrt_s",
      mo.std / (o.interval_us as f64 * 1e-6).sqrt(),
    );
    put(&mut sc, "ret_kurtosis", mo.excess_kurtosis);
  }
  if let Some(a) = stats::hill_tail_index(&abs, 0.05) {
    put(&mut sc, "hill_alpha", a);
  }
  let band = if rets.is_empty() {
    0.0
  } else {
    1.96 / (rets.len() as f64).sqrt()
  };
  let acf_r = stats::acf(&rets, o.lags);
  if !acf_r.is_empty() {
    put(&mut sc, "acf_ret_lag1", acf_r[0]);
    put(
      &mut sc,
      "acf_ret_outside",
      acf_r.iter().filter(|r| r.abs() > band).count() as f64 / acf_r.len() as f64,
    );
  }
  let acf_a = stats::acf(&abs, o.lags);
  if !acf_a.is_empty() {
    put(
      &mut sc,
      "acf_abs_mean1_5",
      mean(&acf_a[..acf_a.len().min(5)]),
    );
    put(&mut sc, "acf_abs_last", *acf_a.last().unwrap());
  }
  // volume bucket i+1 goes with return i
  if let Some(c) = stats::corr(&abs, vols.get(1..).unwrap_or(&[])) {
    put(&mut sc, "corr_absret_volume", c);
  }

  // ---- order flow -------------------------------------------------------
  let signs = stats::order_signs(&trades);
  let facf = stats::acf(&signs, o.flow_lags);
  if facf.len() >= 10 {
    let fband = 1.96 / (signs.len() as f64).sqrt();
    put(&mut sc, "flow_acf_lag1", facf[0]);
    put(&mut sc, "flow_acf_lag10", facf[9]);
    put(
      &mut sc,
      "flow_memory_lags",
      facf.iter().take_while(|r| **r > fband).count() as f64,
    );
    let run = facf.iter().take_while(|r| **r > fband).count();
    if let Some(f) = stats::power_law_fit(&facf[..run], fband) {
      put(&mut sc, "flow_gamma", f.gamma);
      put(&mut sc, "flow_gamma_r2", f.r2);
    }
  }

  // ---- impact -----------------------------------------------------------
  if let Some((slope, _)) = stats::impact(&trades, o.interval_us).fit {
    put(&mut sc, "impact_exponent", slope);
  }

  // ---- book: replay the log, sample on the latent grid ------------------
  let period = m.latent_period_us.max(1);
  let mut next = warm.div_ceil(period) * period;
  let mut rp = BookReplay::new();
  let mut acc = BookAcc::default();
  let mut crossed = 0u64;
  let mid = |rp: &BookReplay| Some((rp.best_bid()?.0 as f64 + rp.best_ask()?.0 as f64) * 0.5);
  // parent id -> (start time, sign, volume, mid before, mid after)
  let mut open: BTreeMap<u64, (u64, f64, f64, f64, f64)> = BTreeMap::new();
  for r in &ep.events {
    while next < r.t_us {
      if next >= warm {
        acc.sample(&rp);
      }
      next += period;
    }
    let parent = if r.kind == kind::TRADE {
      parents.get(&r.id).copied()
    } else {
      None
    };
    if let (Some(p), Some(m0)) = (parent, mid(&rp)) {
      let sign = if r.side == side::BID { 1.0 } else { -1.0 };
      open.entry(p).or_insert((r.t_us, sign, 0.0, m0, m0)).2 += r.qty as f64;
    }
    rp.apply(r);

    if let (Some(p), Some(m1)) = (parent, mid(&rp)) {
      if let Some(x) = open.get_mut(&p) {
        x.4 = m1;
      }
    }
    if r.kind == kind::ADD {
      if let (Some(b), Some(a)) = (rp.best_bid(), rp.best_ask()) {
        if b.0 >= a.0 {
          crossed += 1;
        }
      }
    }
  }

  let volume: f64 = trades.iter().map(|t| t.quantity as f64).sum();
  let sigma = sc.get("ret_std").copied().unwrap_or(f64::NAN);
  let parent_pairs: Vec<(f64, f64)> = open
    .values()
    .filter(|x| x.0 >= warm && sigma > 0.0)
    .map(|x| (x.2 / volume.max(1.0), x.1 * (x.4 - x.3) / sigma))
    .collect();

  let thin = |v: Vec<f64>| -> Vec<f64> {
    let step = (v.len() / 2000).max(1);
    v.into_iter().step_by(step).collect()
  };
  let times: Vec<u64> = ep
    .events
    .iter()
    .filter(|r| r.t_us >= warm)
    .map(|r| r.t_us)
    .collect();
  let dists = [
    thin(acc.spreads.clone()),
    thin(acc.q_qty.clone()),
    thin(trades.iter().map(|t| t.quantity as f64).collect()),
    thin(
      times
        .windows(2)
        .map(|w| ((w[1] - w[0]) as f64).ln_1p())
        .collect(),
    ),
  ];
  let types: Vec<u8> = ep
    .events
    .iter()
    .filter(|r| r.t_us >= warm)
    .map(|r| r.kind * 2 + r.side)
    .collect();
  put(
    &mut sc,
    "ordering_increment",
    crate::realism::ordering_increment(&types),
  );

  put(&mut sc, "replay_errors", rp.errors as f64);
  put(&mut sc, "crossed_adds", crossed as f64);

  let samples = (acc.n + acc.empty).max(1);
  put(
    &mut sc,
    "empty_side_frac",
    acc.empty as f64 / samples as f64,
  );
  if !acc.spreads.is_empty() {
    let mut sp = acc.spreads.clone();
    put(&mut sc, "spread_mean", mean(&sp));
    put(&mut sc, "spread_median", quantile(&mut sp, 0.5));
    put(&mut sc, "spread_p95", quantile(&mut sp, 0.95));
    put(
      &mut sc,
      "spread_one_tick_frac",
      acc.spreads.iter().filter(|s| **s <= 1.0).count() as f64 / acc.spreads.len() as f64,
    );
    // mean reversion: AR(1) coefficient on the grid and the half-life it implies
    if let Some(&phi) = stats::acf(&acc.spreads, 1).first() {
      put(&mut sc, "spread_acf1", phi);
      if phi > 0.0 && phi < 1.0 {
        put(
          &mut sc,
          "spread_halflife_s",
          0.5f64.ln() / phi.ln() * period as f64 * 1e-6,
        );
      }
    }
    let (mut qo, mut qq) = (acc.q_orders.clone(), acc.q_qty.clone());
    put(&mut sc, "queue_orders_mean", mean(&qo));
    put(&mut sc, "queue_orders_p95", quantile(&mut qo, 0.95));
    put(&mut sc, "queue_qty_mean", mean(&qq));
    put(&mut sc, "queue_qty_p95", quantile(&mut qq, 0.95));
  }
  let book_shape: Vec<f64> = if acc.n > 0 {
    acc.shape.iter().map(|v| v / acc.n as f64).collect()
  } else {
    vec![]
  };
  if let Some(peak) = book_shape
    .iter()
    .copied()
    .reduce(f64::max)
    .filter(|p| *p > 0.0)
  {
    put(&mut sc, "shape_touch_vs_peak", book_shape[0] / peak);
    let at = book_shape.iter().position(|v| *v == peak).unwrap_or(0);
    put(&mut sc, "shape_peak_ticks", at as f64);
  }

  EpisodeMetrics {
    episode: m.episode,
    model: m.config.kind.info().name.to_string(),
    seed: m.seed,
    generated_ok: m.health.ok,
    issues: m.health.issues.clone(),
    scalars: sc,
    book_shape,
    config: m
      .config
      .values
      .iter()
      .map(|(k, v)| (k.clone(), *v))
      .collect(),
    parents: parent_pairs,
    dists,
  }
}
