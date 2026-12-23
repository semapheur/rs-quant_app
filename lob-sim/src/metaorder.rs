use crate::draw::Draw;
use lob_core::Side;

const ALPHA: f64 = 1.5; // tail of parent-order length

/// Several parent orders worked at once: (side, child orders left, parent id).
pub struct MetaOrders {
  live: Vec<(Side, u32, u64)>,
  next_id: u64,
}

impl MetaOrders {
  pub fn new(n: usize, d: &mut Draw) -> Self {
    let mut m = Self {
      live: Vec::new(),
      next_id: 0,
    };
    for _ in 0..n.max(1) {
      let parent = m.fresh(d);
      m.live.push(parent);
    }
    m
  }

  fn fresh(&mut self, d: &mut Draw) -> (Side, u32, u64) {
    self.next_id += 1;
    let len = (1.0 - d.uni()).powf(-1.0 / ALPHA).min(10_000.0);
    (d.coin(), len as u32, self.next_id)
  }

  /// (side, parent id) of the next child order.
  pub fn next(&mut self, d: &mut Draw) -> (Side, u64) {
    let i = (d.uni() * self.live.len() as f64) as usize;
    let (side, left, id) = self.live[i];
    if left <= 1 {
      let parent = self.fresh(d);
      self.live[i] = parent;
    } else {
      self.live[i].1 -= 1;
    }
    (side, id)
  }

  /// Latent: signed log size of the unfinished parent orders.
  pub fn pressure(&self) -> f64 {
    let sum: f64 = self
      .live
      .iter()
      .map(|&(s, left, _)| {
        let sign = if matches!(s, Side::Bid) { 1.0 } else { -1.0 };
        sign * (left as f64).ln_1p()
      })
      .sum();
    sum / self.live.len() as f64
  }
}
