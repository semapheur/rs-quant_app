//! Queue-reactive model (simplified after Huang, Lehalle and Rosenbaum).
//! Arrival rates depend on how long the queue at that price level already is:
//! busy queues attract fewer new orders, and market orders come faster when the
//! queue they would hit is short. Prices then move when touch queues empty out.
//! Simplification: cancellations stay uniform over all resting orders.
//!
//! Convention assumed: a market order with `Side::Bid` is a buy and consumes the asks.

use crate::{draw::Draw, Model};
use lob_core::*;
use lob_proto::ModelConfig;

const K: usize = 5; // price levels modelled on each side, counted from the touch

#[derive(Clone, Copy)]
struct P {
  add: f64,
  decay: f64,
  q_ref: f64,
  improve: f64,
  market: f64,
  cancel: f64,
  limit_size: u32,
  market_size: u32,
}

impl P {
  fn from_cfg(c: &ModelConfig) -> Self {
    Self {
      add: c.get("add"),
      decay: c.get("decay"),
      q_ref: c.get("q_ref"),
      improve: c.get("improve"),
      market: c.get("market"),
      cancel: c.get("cancel"),
      limit_size: c.get_u32("limit_size"),
      market_size: c.get_u32("market_size"),
    }
  }
}

#[derive(Clone, Copy)]
enum Act {
  Add(Side, Price),
  Market(Side),
  Cancel,
}

pub struct QueueReactive {
  d: Draw,
  next_id: u64,
  p: P,
  last_mid2: Price,
  bids: Vec<(u32, u64)>, // scratch: top-K levels per side, refreshed every step
  asks: Vec<(u32, u64)>,
}

/// Resting quantity at `px` in a depth listing (0 if the level is empty).
fn qty(levels: &[(u32, u64)], px: Price) -> u64 {
  levels.iter().find(|l| l.0 == px).map_or(0, |l| l.1)
}

impl QueueReactive {
  pub fn new(seed: u64, cfg: &ModelConfig, start_mid: Price) -> Self {
    Self {
      d: Draw::new(seed),
      next_id: 0,
      p: P::from_cfg(cfg),
      last_mid2: start_mid * 2,
      bids: Vec::with_capacity(K),
      asks: Vec::with_capacity(K),
    }
  }

  fn id(&mut self) -> u64 {
    self.next_id += 1;
    self.next_id
  }
}

impl Model for QueueReactive {
  fn configure(&mut self, cfg: &ModelConfig) {
    self.p = P::from_cfg(cfg);
  }

  fn step(&mut self, book: &mut Book, out: &mut Vec<Event>) -> f64 {
    let p = self.p;
    let n = book.live_orders() as f64;
    if let (Some(b), Some(a)) = (book.best_bid(), book.best_ask()) {
      self.last_mid2 = a + b;
    }
    let max = book.max_price();
    let mid = self.last_mid2 / 2;
    let bb = book.best_bid().unwrap_or_else(|| {
      let ask = book.best_ask().unwrap_or(mid + 1);
      ask.min(mid).saturating_sub(1).max(1)
    });
    let ba = book.best_ask().unwrap_or_else(|| (mid.max(bb) + 1).min(max));
    let ls = p.limit_size.max(1) as f64; // queue sizes in units of one typical order
                                         // the K best populated levels on each side cover every populated tick within K of the touch
    book.depth(Side::Bid, K as _, &mut self.bids);
    book.depth(Side::Ask, K as _, &mut self.asks);

    let mut acts: Vec<Act> = Vec::with_capacity(2 * K + 5);
    let mut w: Vec<f64> = Vec::with_capacity(2 * K + 5);

    // arrivals at each of the K levels per side: fewer where the queue is already long
    for k in 0..K {
      let dk = k as Price;
      let depth_factor = p.decay.powi(k as i32);
      if bb > dk {
        let px = bb - dk;
        let q = qty(&self.bids, px) as f64 / ls;
        acts.push(Act::Add(Side::Bid, px));
        w.push(p.add * depth_factor / (1.0 + q / p.q_ref));
      }
      if ba + dk <= max {
        let px = ba + dk;
        let q = qty(&self.asks, px) as f64 / ls;
        acts.push(Act::Add(Side::Ask, px));
        w.push(p.add * depth_factor / (1.0 + q / p.q_ref));
      }
    }

    // orders placed inside a wide spread close it
    let spread = ba.saturating_sub(bb);
    if spread > 1 {
      let gap = ((spread - 1) as f64).min(5.0);
      acts.push(Act::Add(Side::Bid, bb + 1));
      w.push(p.improve * gap);
      acts.push(Act::Add(Side::Ask, ba - 1));
      w.push(p.improve * gap);
    }

    // market orders are quicker when the queue they would hit is short
    let q_bid = qty(&self.bids, bb) as f64 / ls;
    let q_ask = qty(&self.asks, ba) as f64 / ls;
    acts.push(Act::Market(Side::Bid)); // buyers hit the asks
    w.push(p.market * p.q_ref / (p.q_ref + q_ask));
    acts.push(Act::Market(Side::Ask)); // sellers hit the bids
    w.push(p.market * p.q_ref / (p.q_ref + q_bid));

    acts.push(Act::Cancel);
    w.push(p.cancel * n);

    let total = w.iter().sum::<f64>().max(1e-9);
    let dt = self.d.exp(total);
    match acts[self.d.pick(&w, total)] {
      Act::Add(side, price) => {
        let id = self.id();
        book.limit(id, side, price, p.limit_size, out);
      }
      Act::Market(side) => {
        let id = self.id();
        book.market(id, side, p.market_size, out);
      }
      Act::Cancel => {
        let r = &mut self.d;
        if let Some(id) = book.sample_live(|| r.raw()) {
          book.cancel(id, out);
        }
      }
    }
    dt
  }
}
