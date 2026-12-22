//! Hawkes order flow: every market order raises the intensity of further market
//! orders for a while (exponential memory). Buy and sell intensities excite each
//! other, with `side_bias` setting how much stays on the same side.
//! Simulated by Ogata thinning: intensity only decays between events, so the
//! current total is a valid upper bound for the next candidate time.

use crate::{draw::Draw, Model};
use lob_core::*;
use lob_proto::ModelConfig;

#[derive(Clone, Copy)]
struct P {
  limit: f64,
  cancel: f64,
  mu: f64,
  branching: f64,
  beta: f64,
  side_bias: f64,
  thinning: f64,
  offset_scale: f64,
  limit_size: u32,
  market_size: u32,
}

impl P {
  fn from_cfg(c: &ModelConfig) -> Self {
    Self {
      limit: c.get("limit"),
      cancel: c.get("cancel"),
      mu: c.get("mu"),
      branching: c.get("branching"),
      beta: c.get("beta"),
      side_bias: c.get("side_bias"),
      thinning: c.get("thinning"),
      offset_scale: c.get("offset_scale"),
      limit_size: c.get_u32("limit_size"),
      market_size: c.get_u32("market_size"),
    }
  }
}

pub struct Hawkes {
  d: Draw,
  next_id: u64,
  p: P,
  last_mid2: Price,
  eb: f64, // excitation added to buy-order intensity
  es: f64, // excitation added to sell-order intensity
}

impl Hawkes {
  pub fn new(seed: u64, cfg: &ModelConfig, start_mid: Price) -> Self {
    Self {
      d: Draw::new(seed),
      next_id: 0,
      p: P::from_cfg(cfg),
      last_mid2: start_mid * 2,
      eb: 0.0,
      es: 0.0,
    }
  }

  fn id(&mut self) -> u64 {
    self.next_id += 1;
    self.next_id
  }

  fn hit(&mut self, book: &mut Book, out: &mut Vec<Event>, side: Side) {
    let a = self.p.branching * self.p.beta; // total excitation per event
    let (same, cross) = (a * self.p.side_bias, a * (1.0 - self.p.side_bias));
    match side {
      Side::Bid => {
        self.eb += same;
        self.es += cross;
      }
      Side::Ask => {
        self.es += same;
        self.eb += cross;
      }
    }
    let id = self.id();
    book.market(id, side, self.p.market_size, out);
  }
}

impl Model for Hawkes {
  fn configure(&mut self, cfg: &ModelConfig) {
    self.p = P::from_cfg(cfg);
  }

  fn latents(&self, _book: &Book, out: &mut Vec<(&'static str, f64)>) {
    out.push(("exc_buy", self.eb));
    out.push(("exc_sell", self.es));
  }

  fn step(&mut self, book: &mut Book, out: &mut Vec<Event>) -> f64 {
    let p = self.p;
    let n = book.live_orders() as f64;
    let (lim, canc, base) = (p.limit, p.cancel * n, 0.5 * p.mu);

    // candidate time from an upper bound on the total intensity
    let bound = lim + canc + 2.0 * base + self.eb + self.es;
    let dt = self.d.exp(bound);
    let decay = (-p.beta * dt).exp();
    self.eb *= decay;
    self.es *= decay;

    let (lb, ls) = (base + self.eb, base + self.es);
    let total = lim + canc + lb + ls;
    if self.d.uni() * bound >= total {
      return dt; // thinned: time passes, nothing happens
    }

    if let (Some(b), Some(a)) = (book.best_bid(), book.best_ask()) {
      self.last_mid2 = a + b;
    }
    let u = self.d.uni() * total;
    if u < lim {
      // liquidity moves away from the price while a burst is under way
      let ratio = ((self.eb + self.es) / p.mu.max(1e-9)).min(5.0);
      let off = (1.0 + self.d.exp(1.0 / p.offset_scale)) * (1.0 + p.thinning * ratio);
      let mid = self.last_mid2 as f64 * 0.5;
      let side = self.d.coin();
      let price = match side {
        Side::Bid => (mid - off).floor().max(0.0) as Price,
        Side::Ask => (mid + off).ceil().min(book.max_price() as f64) as Price,
      };
      let id = self.id();
      book.limit(id, side, price, p.limit_size, out);
    } else if u < lim + lb {
      self.hit(book, out, Side::Bid);
    } else if u < lim + lb + ls {
      self.hit(book, out, Side::Ask);
    } else {
      let r = &mut self.d;
      if let Some(id) = book.sample_live(|| r.raw()) {
        book.cancel(id, out);
      }
    }
    dt
  }
}
