use lob_core::*;
use rand::{rngs::SmallRng, RngExt, SeedableRng};

#[derive(Clone, Copy)]
pub struct Params {
  pub limit: f64,
  pub market: f64,
  pub cancel: f64,
  pub offset_scale: f64,
  pub market_size: u32,
  pub limit_size: u32,
}

pub struct Sim {
  rng: SmallRng,
  next_id: u64,
  last_mid: Price,
  pub p: Params,
}

impl Sim {
  pub fn new(seed: u64, p: Params, start_mid: Price) -> Self {
    Self {
      rng: SmallRng::seed_from_u64(seed),
      next_id: 0,
      last_mid: start_mid,
      p,
    }
  }

  // Advance one event. Returns elapsed simulated seconds
  pub fn step(&mut self, book: &mut Book, out: &mut Vec<Event>) -> f64 {
    let n = book.live_orders() as f64;
    let total = self.p.limit + self.p.market + self.p.cancel * n;
    let dt = -(1.0 - self.rng.random::<f64>()).ln() / total;
    let u = self.rng.random::<f64>() * total;

    if let (Some(b), Some(a)) = (book.best_bid(), book.best_ask()) {
      self.last_mid = (a + b) / 2;
    }
    let side = if self.rng.random::<bool>() {
      Side::Bid
    } else {
      Side::Ask
    };

    if u < self.p.limit {
      // exponential offset from mid, in ticks, minimum 1
      let off = 1 + (-(1.0 - self.rng.random::<f64>()).ln() * self.p.offset_scale) as u32;
      let price = match side {
        Side::Bid => self.last_mid.saturating_sub(off),
        Side::Ask => (self.last_mid + off).min(book.max_price()),
      };

      let id = self.id();
      book.limit(id, side, price, self.p.limit_size, out);
    } else if u < self.p.limit + self.p.market {
      let id = self.id();
      book.market(id, side, self.p.market_size, out);
    } else {
      let r = &mut self.rng;
      if let Some(id) = book.sample_live(|| r.random::<u64>()) {
        book.cancel(id, out);
      }
    }
    dt
  }

  #[inline]
  fn id(&mut self) -> u64 {
    self.next_id += 1;
    self.next_id
  }
}
