//! Stylized model: Poisson order flow plus switchable realism features.

use crate::Model;
use lob_core::*;
use lob_proto::ModelConfig;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::f64::consts::TAU;

#[derive(Clone, Copy)]
struct Params {
  limit: f64,
  market: f64,
  cancel: f64,
  offset_scale: f64, // mean limit offset from the reference price, in ticks
  market_size: u32,
  limit_size: u32,
  // 1. order sizes: Pareto tail index (<= 1 = fixed sizes), truncated at size_cap
  size_alpha: f64,
  size_cap: u32,
  // 2. probability a market order has the same side as the previous one (0.5 = no memory)
  flow_persist: f64,
  // 3. log-intensity Ornstein-Uhlenbeck: mean reversion rate (/s) and noise (sigma = 0 disables)
  vol_kappa: f64,
  vol_sigma: f64,
  // 4. latent fundamental value: random-walk volatility (ticks per sqrt(s)) and its weight in the reference price
  fund_sigma: f64,
  fund_weight: f64,
  // 5. limit offset tail index (<= 1 = exponential offsets)
  offset_alpha: f64,
  // 6. activity multiplier 1 + amp * cos(2 pi t / period): busy at both ends of the "session"
  tod_amp: f64,
  tod_period_s: f64,
  // how strongly the volatility multiplier thins the book: offsets and market sizes scale by m^vol_liq
  vol_liq: f64,
  // news jumps in the fundamental: rate (/s), mean size (ticks), volatility kick per jump
  jump_rate: f64,
  jump_scale: f64,
  jump_kick: f64,
}

impl Params {
  fn from_cfg(c: &ModelConfig) -> Self {
    Self {
      limit: c.get("limit"),
      market: c.get("market"),
      cancel: c.get("cancel"),
      offset_scale: c.get("offset_scale"),
      market_size: c.get_u32("market_size"),
      limit_size: c.get_u32("limit_size"),
      size_alpha: c.get("size_alpha"),
      size_cap: c.get_u32("size_cap"),
      flow_persist: c.get("flow_persist"),
      vol_kappa: c.get("vol_kappa"),
      vol_sigma: c.get("vol_sigma"),
      fund_sigma: c.get("fund_sigma"),
      fund_weight: c.get("fund_weight"),
      offset_alpha: c.get("offset_alpha"),
      tod_amp: c.get("tod_amp"),
      tod_period_s: c.get("tod_period_s"),
      vol_liq: c.get("vol_liq"),
      jump_rate: c.get("jump_rate"),
      jump_scale: c.get("jump_scale"),
      jump_kick: c.get("jump_kick"),
    }
  }
}

pub struct Stylized {
  rng: ChaCha8Rng,
  next_id: u64,
  last_mid2: Price, // 2 * mid, so half-ticks survive
  last_mkt: Side,
  vol_x: f64, // log of the market-order intensity multiplier
  fund: f64,  // fundamental value, in ticks
  t: f64,     // sim time, for the time-of-day curve
  p: Params,
}

impl Stylized {
  pub fn new(seed: u64, cfg: &ModelConfig, start_mid: Price) -> Self {
    Self {
      rng: ChaCha8Rng::seed_from_u64(seed),
      next_id: 0,
      last_mid2: start_mid * 2,
      last_mkt: Side::Bid,
      vol_x: 0.0,
      fund: start_mid as f64,
      t: 0.0,
      p: Params::from_cfg(cfg),
    }
  }

  fn normal(&mut self) -> f64 {
    let u1 = 1.0 - self.rng.random::<f64>();
    let u2 = self.rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
  }

  fn coin(&mut self) -> Side {
    if self.rng.random::<bool>() {
      Side::Bid
    } else {
      Side::Ask
    }
  }

  /// Order size with mean `mean`: fixed, or Pareto when size_alpha > 1.
  fn size(&mut self, mean: u32) -> u32 {
    let a = self.p.size_alpha;
    if a <= 1.0 {
      return mean;
    }
    let xm = mean as f64 * (a - 1.0) / a; // Pareto minimum that gives the requested mean
    let u = 1.0 - self.rng.random::<f64>();
    let cap = self.p.size_cap.max(mean) as f64;
    ((xm * u.powf(-1.0 / a)).round().min(cap) as u32).max(1)
  }

  /// Limit order offset in ticks (>= 1), mean about `offset_scale`.
  fn offset(&mut self) -> u32 {
    let u = 1.0 - self.rng.random::<f64>();
    let (s, a) = (self.p.offset_scale, self.p.offset_alpha);
    let x = if a > 1.0 {
      // Lomax (Pareto II): starts at 0 like the exponential, but with a power-law tail
      s * (a - 1.0) * (u.powf(-1.0 / a) - 1.0)
    } else {
      -u.ln() * s
    };
    1 + x.min(1e6) as u32
  }

  #[inline]
  fn id(&mut self) -> u64 {
    self.next_id += 1;
    self.next_id
  }
}

impl Model for Stylized {
  fn configure(&mut self, cfg: &ModelConfig) {
    self.p = Params::from_cfg(cfg);
  }

  fn latents(&self, book: &Book, out: &mut Vec<(&'static str, f64)>) {
    out.push(("log_vol", self.vol_x));
    out.push((
      "mispricing",
      self.fund - crate::mid_of(book, self.last_mid2),
    ));
    out.push((
      "last_mkt_sign",
      if matches!(self.last_mkt, Side::Bid) {
        1.0
      } else {
        -1.0
      },
    ));
  }

  fn step(&mut self, book: &mut Book, out: &mut Vec<Event>) -> f64 {
    let p = self.p;
    let n = book.live_orders() as f64;

    // 3. volatility clustering: normalised so the long-run mean multiplier is about 1
    let var = if p.vol_kappa > 0.0 {
      p.vol_sigma.powi(2) / (2.0 * p.vol_kappa)
    } else {
      0.0
    };
    let m = (self.vol_x - 0.5 * var).exp();
    let liq = m.powf(p.vol_liq);
    // 6. time of day
    let tod = if p.tod_amp > 0.0 && p.tod_period_s > 0.0 {
      1.0 + p.tod_amp * (TAU * (self.t % p.tod_period_s) / p.tod_period_s).cos()
    } else {
      1.0
    };

    let lim = p.limit * tod;
    let mkt = p.market * tod * m;
    let total = lim + mkt + p.cancel * n;
    let dt = -(1.0 - self.rng.random::<f64>()).ln() / total;
    let u = self.rng.random::<f64>() * total;

    // advance the latent state
    self.t += dt;
    let (z1, z2) = (self.normal(), self.normal());
    self.vol_x += -p.vol_kappa * self.vol_x * dt + p.vol_sigma * dt.sqrt() * z1;
    self.fund += p.fund_sigma * dt.sqrt() * z2;
    if p.jump_rate > 0.0 && self.rng.random::<f64>() < p.jump_rate * dt {
      let u = 1.0 - self.rng.random::<f64>();
      let mag = p.jump_scale * 1.5 * (u.powf(-1.0 / 2.5) - 1.0); // Lomax, tail index 2.5, mean = jump_scale
      let sign = if self.rng.random::<bool>() { 1.0 } else { -1.0 };
      self.fund += sign * mag;
      self.vol_x += p.jump_kick * (mag / p.jump_scale).ln_1p(); // big news -> volatility burst
    }
    self.vol_x = self.vol_x.clamp(-2.0, 2.0);
    self.fund = self.fund.clamp(1.0, book.max_price() as f64);

    if let (Some(b), Some(a)) = (book.best_bid(), book.best_ask()) {
      self.last_mid2 = a + b;
    }
    // 4. liquidity providers quote around a blend of the mid and the fundamental value
    let mid = self.last_mid2 as f64 * 0.5;
    let rf = (1.0 - p.fund_weight) * mid + p.fund_weight * self.fund;

    if u < lim {
      let side = self.coin();
      let off = (self.offset() as f64 * liq).max(1.0);
      let price = match side {
        Side::Bid => (rf - off).floor().max(0.0) as Price,
        Side::Ask => (rf + off).ceil().min(book.max_price() as f64) as Price,
      };
      let q = self.size(p.limit_size);
      let id = self.id();
      book.limit(id, side, price, q, out);
    } else if u < lim + mkt {
      // 2. order-flow persistence
      let same = self.rng.random::<f64>() < p.flow_persist;
      let side = if same {
        self.last_mkt
      } else {
        match self.last_mkt {
          Side::Bid => Side::Ask,
          Side::Ask => Side::Bid,
        }
      };
      self.last_mkt = side;
      let q = (self.size(p.market_size) as f64 * liq).round().max(1.0) as u32;
      let id = self.id();
      book.market(id, side, q, out);
    } else {
      let r = &mut self.rng;
      if let Some(id) = book.sample_live(|| r.random::<u64>()) {
        book.cancel(id, out);
      }
    }
    dt
  }
}
