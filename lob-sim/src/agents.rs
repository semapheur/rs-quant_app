//! Agent-based market: four kinds of participant, each with one simple rule.
//!   noise traders      random market and limit orders
//!   value investors    market orders against the gap to a hidden fair value
//!   trend followers    market orders along a fast-vs-slow average of the mid
//!   market maker       keeps posting quotes, leaning against recent one-sided flow
//! Event times come from competing rates, so state-dependent rates (value and
//! trend traders speed up as the signal grows) are handled exactly.

use crate::{draw::Draw, metaorder::MetaOrders, Model};
use lob_core::*;
use lob_proto::ModelConfig;

const FLOW_TAU: f64 = 5.0; // memory of the signed-flow estimate, seconds
const VOL_TAU: f64 = 10.0; // memory of the volatility estimate, seconds

#[derive(Clone, Copy)]
struct P {
  noise_market: f64,
  noise_limit: f64,
  fund_rate: f64,
  fund_scale: f64,
  fund_sigma: f64,
  chart_rate: f64,
  chart_scale: f64,
  chart_fast: f64,
  chart_slow: f64,
  mm_rate: f64,
  mm_half_spread: f64,
  mm_skew: f64,
  mm_risk: f64,
  cancel: f64,
  offset_scale: f64,
  limit_size: u32,
  market_size: u32,
}

impl P {
  fn from_cfg(c: &ModelConfig) -> Self {
    Self {
      noise_market: c.get("noise_market"),
      noise_limit: c.get("noise_limit"),
      fund_rate: c.get("fund_rate"),
      fund_scale: c.get("fund_scale"),
      fund_sigma: c.get("fund_sigma"),
      chart_rate: c.get("chart_rate"),
      chart_scale: c.get("chart_scale"),
      chart_fast: c.get("chart_fast"),
      chart_slow: c.get("chart_slow"),
      mm_rate: c.get("mm_rate"),
      mm_half_spread: c.get("mm_half_spread"),
      mm_skew: c.get("mm_skew"),
      mm_risk: c.get("mm_risk"),
      cancel: c.get("cancel"),
      offset_scale: c.get("offset_scale"),
      limit_size: c.get_u32("limit_size"),
      market_size: c.get_u32("market_size"),
    }
  }
}

pub struct Agents {
  d: Draw,
  next_id: u64,
  p: P,
  last_mid2: Price,
  fund: f64,     // hidden fair value, in ticks
  ema_fast: f64, // trend followers' fast average of the mid
  ema_slow: f64,
  flow: f64, // decaying signed count of market orders (+ = net buying)
  vol2: f64, // smoothed squared mid change per second
  prev_mid: f64,
  last_child: Option<(u64, u64)>,
  meta: MetaOrders,
}

impl Agents {
  pub fn new(seed: u64, cfg: &ModelConfig, start_mid: Price) -> Self {
    let m = start_mid as f64;
    let mut d = Draw::new(seed);
    let meta = MetaOrders::new(5, &mut d);
    Self {
      d,
      next_id: 0,
      p: P::from_cfg(cfg),
      last_mid2: start_mid * 2,
      fund: m,
      ema_fast: m,
      ema_slow: m,
      flow: 0.0,
      vol2: 0.0,
      prev_mid: m,
      last_child: None,
      meta,
    }
  }

  fn id(&mut self) -> u64 {
    self.next_id += 1;
    self.next_id
  }

  fn market(&mut self, book: &mut Book, out: &mut Vec<Event>, side: Side) {
    self.flow += if matches!(side, Side::Bid) { 1.0 } else { -1.0 };
    let id = self.id();
    book.market(id, side, self.p.market_size, out);
  }

  /// Rest an order at (about) `x`, rounded away from the mid so it does not cross.
  fn quote(&mut self, book: &mut Book, out: &mut Vec<Event>, side: Side, x: f64) {
    let max = book.max_price() as f64;
    let price = match side {
      Side::Bid => x.floor().clamp(0.0, max) as Price,
      Side::Ask => x.ceil().min(max) as Price,
    };
    let id = self.id();
    book.limit(id, side, price, self.p.limit_size, out);
  }
}

impl Model for Agents {
  fn configure(&mut self, cfg: &ModelConfig) {
    self.p = P::from_cfg(cfg);
  }

  fn take_child(&mut self) -> Option<(u64, u64)> {
    self.last_child.take()
  }

  fn latents(&self, book: &Book, out: &mut Vec<(&'static str, f64)>) {
    out.push((
      "mispricing",
      self.fund - crate::mid_of(book, self.last_mid2),
    ));
    out.push(("trend", self.ema_fast - self.ema_slow));
    out.push(("flow", self.flow));
    out.push(("vol", self.vol2.sqrt()));
    out.push(("meta_pressure", self.meta.pressure()));
  }

  fn step(&mut self, book: &mut Book, out: &mut Vec<Event>) -> f64 {
    let p = self.p;
    let n = book.live_orders() as f64;
    if let (Some(b), Some(a)) = (book.best_bid(), book.best_ask()) {
      self.last_mid2 = a + b;
    }
    let mid = self.last_mid2 as f64 * 0.5;
    let dev = self.fund - mid; // > 0: price below fair value
    let trend = self.ema_fast - self.ema_slow; // > 0: price rising

    // rates: noise mkt, noise limit, value, trend, market maker, cancel
    let w = [
      p.noise_market,
      p.noise_limit,
      p.fund_rate * (dev.abs() / p.fund_scale).min(3.0),
      p.chart_rate * (trend.abs() / p.chart_scale).min(3.0),
      p.mm_rate,
      p.cancel * n,
    ];
    let total = w.iter().sum::<f64>().max(1e-6);
    let dt = self.d.exp(total);
    let k = self.d.pick(&w, total);

    // latent state
    let z = self.d.normal();
    self.fund = (self.fund + p.fund_sigma * dt.sqrt() * z).clamp(1.0, book.max_price() as f64);
    self.flow *= (-dt / FLOW_TAU).exp();
    self.ema_fast += (mid - self.ema_fast) * (1.0 - (-dt / p.chart_fast).exp());
    self.ema_slow += (mid - self.ema_slow) * (1.0 - (-dt / p.chart_slow).exp());
    let rate = (mid - self.prev_mid).powi(2) / dt;
    self.vol2 += (rate - self.vol2) * (1.0 - (-dt / VOL_TAU).exp());
    self.prev_mid = mid;

    match k {
      0 => {
        let (side, parent) = self.meta.next(&mut self.d);
        self.market(book, out, side);
        self.last_child = Some((self.next_id, parent)); // (order id, parent id)
      }
      1 => {
        let side = self.d.coin();
        let off = 1.0 + self.d.exp(1.0 / p.offset_scale);
        let x = if matches!(side, Side::Bid) {
          mid - off
        } else {
          mid + off
        };
        self.quote(book, out, side, x);
      }
      2 => {
        let side = if dev > 0.0 { Side::Bid } else { Side::Ask };
        self.market(book, out, side);
      }
      3 => {
        let side = if trend > 0.0 { Side::Bid } else { Side::Ask };
        self.market(book, out, side);
      }
      4 => {
        // net buying leaves the maker short, so it quotes higher to attract sellers
        let qm = mid + p.mm_skew * self.flow;
        let hs = p.mm_half_spread + p.mm_risk * self.vol2.sqrt();
        self.quote(book, out, Side::Bid, qm - hs);
        self.quote(book, out, Side::Ask, qm + hs);
      }
      _ => {
        let r = &mut self.d;
        if let Some(id) = book.sample_live(|| r.raw()) {
          book.cancel(id, out);
        }
      }
    }
    dt
  }
}
