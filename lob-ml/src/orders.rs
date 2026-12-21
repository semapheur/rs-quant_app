//! Order-level state rebuilt from the L3 event log: which orders rest at each price, how big
//! they are and how long they have waited. The aggregated book (`BookReplay`) only knows the
//! total size per level; this keeps the individual orders behind it, which is what an L3 feed
//! has over an L2 one (queue length, order-size mix, how old the queue front is, how quickly
//! orders are pulled).
//!
//! ASSUMED record semantics (check them with `lob-ml orders <data>`, which compares this
//! tracker with the book and must report 0 disagreements):
//!   ADD     `id` is a new resting order of `qty` at `price` on `side`
//!   CANCEL  removes `qty` from resting order `id` (all of it when `qty` covers the rest)
//!   TRADE   fills `qty` of the RESTING order named by `id` (or `aux`, see below)
//!   others  ignored
//! Order ids are assumed unique within an episode.

use lob_data::{kind, Rec};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Which field of a TRADE record names the resting order that was hit. If `lob-ml orders`
/// reports disagreements, flip this first.
pub const TRADE_RESTING_IN_AUX: bool = false;

#[derive(Clone, Copy)]
struct Order {
  side: u8,
  price: u32,
  qty: u32,
  born_us: u64,
}

#[derive(Clone, Default)]
struct Level {
  qty: u64,
  /// (time the order arrived, id): the first entry is the front of the queue
  orders: BTreeSet<(u64, u32)>,
}

#[derive(Clone, Default)]
pub struct OrderTracker {
  orders: HashMap<u32, Order>,
  levels: BTreeMap<(u8, u32), Level>,
}

/// What one event did, as far as the order-level features care.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Change {
  None,
  Add {
    qty: u32,
  },
  /// `qty` is what was actually removed; `age_us` how long the order had been resting
  Cancel {
    side: u8,
    price: u32,
    qty: u32,
    age_us: u64,
  },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelStat {
  pub n: usize,
  pub qty: u64,
  /// arrival time of the order at the front of the queue
  pub oldest_us: u64,
}

impl OrderTracker {
  pub fn apply(&mut self, r: &Rec) -> Change {
    match r.kind {
      kind::ADD if r.qty > 0 => {
        self.reduce(r.id, u32::MAX, 0, false); // an id that reappears replaces the old order
        self.orders.insert(
          r.id,
          Order {
            side: r.side,
            price: r.price,
            qty: r.qty,
            born_us: r.t_us,
          },
        );
        let l = self.levels.entry((r.side, r.price)).or_default();
        l.qty += r.qty as u64;
        l.orders.insert((r.t_us, r.id));
        Change::Add { qty: r.qty }
      }
      kind::CANCEL => self.reduce(r.id, r.qty, r.t_us, true),
      kind::TRADE => {
        let id = if TRADE_RESTING_IN_AUX { r.aux } else { r.id };
        self.reduce(id, r.qty, r.t_us, false)
      }
      _ => Change::None,
    }
  }

  /// Number of populated price levels on one side.
  pub fn n_levels(&self, s: u8) -> usize {
    self.best_first(s).count()
  }

  /// Take up to `qty` off order `id`; the order disappears when nothing is left.
  fn reduce(&mut self, id: u32, qty: u32, t_us: u64, is_cancel: bool) -> Change {
    let Some(o) = self.orders.get_mut(&id) else {
      return Change::None; // never rested (a market order) or already gone
    };
    let take = qty.min(o.qty);
    o.qty -= take;
    let (order, gone) = (*o, o.qty == 0);
    if gone {
      self.orders.remove(&id);
    }
    let key = (order.side, order.price);
    if let Some(l) = self.levels.get_mut(&key) {
      l.qty = l.qty.saturating_sub(take as u64);
      if gone {
        l.orders.remove(&(order.born_us, id));
      }
      if l.orders.is_empty() {
        self.levels.remove(&key);
      }
    }
    if is_cancel && take > 0 {
      Change::Cancel {
        side: order.side,
        price: order.price,
        qty: take,
        age_us: t_us.saturating_sub(order.born_us),
      }
    } else {
      Change::None
    }
  }

  /// Orders resting at one price, if any.
  pub fn at(&self, side: u8, price: u32) -> Option<LevelStat> {
    let l = self.levels.get(&(side, price))?;
    Some(LevelStat {
      n: l.orders.len(),
      qty: l.qty,
      oldest_us: l.orders.iter().next().map_or(0, |o| o.0),
    })
  }

  /// Total resting size at one price (0 if none): the figure the book must agree with.
  pub fn qty_at(&self, side: u8, price: u32) -> u64 {
    self.at(side, price).map_or(0, |s| s.qty)
  }
}

/// A resting order as the tokenizer sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrderView {
  pub side: u8,
  pub price: u32,
  /// remaining quantity
  pub qty: u32,
  /// 0 = front of the queue at its level
  pub pos: usize,
  /// 0 = the best populated level of its side
  pub level_rank: usize,
}

impl OrderTracker {
  /// Populated levels of one side, best first.
  fn best_first(&self, s: u8) -> Box<dyn Iterator<Item = (&(u8, u32), &Level)> + '_> {
    let r = self.levels.range((s, 0)..=(s, u32::MAX));
    if s == lob_data::side::BID {
      Box::new(r.rev())
    } else {
      Box::new(r)
    }
  }

  pub fn best(&self, s: u8) -> Option<u32> {
    self.best_first(s).next().map(|(k, _)| k.1)
  }

  pub fn level_rank(&self, s: u8, price: u32) -> usize {
    self.best_first(s).take_while(|(k, _)| k.1 != price).count()
  }

  pub fn price_at_rank(&self, s: u8, rank: usize) -> Option<u32> {
    self.best_first(s).nth(rank).map(|(k, _)| k.1)
  }

  pub fn order(&self, id: u32) -> Option<OrderView> {
    let o = self.orders.get(&id)?;
    let l = self.levels.get(&(o.side, o.price))?;
    let pos = l.orders.iter().position(|&(_, i)| i == id)?;
    Some(OrderView {
      side: o.side,
      price: o.price,
      qty: o.qty,
      pos,
      level_rank: self.level_rank(o.side, o.price),
    })
  }

  /// The order at queue position `pos` of a level (used when generating).
  pub fn id_at(&self, s: u8, price: u32, pos: usize) -> Option<u32> {
    self
      .levels
      .get(&(s, price))?
      .orders
      .iter()
      .nth(pos)
      .map(|&(_, i)| i)
  }

  /// Fill `qty` of the resting (maker) order `id`, whichever TRADE field names it.
  pub fn fill(&mut self, maker: u32, qty: u32) {
    self.reduce(maker, qty, 0, false);
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use lob_data::side;

  fn rec(t_us: u64, k: u8, id: u32, aux: u32, s: u8, price: u32, qty: u32) -> Rec {
    Rec {
      t_us,
      id,
      aux,
      price,
      qty,
      kind: k,
      side: s,
      _pad: [0; 6],
    }
  }

  fn trade(t_us: u64, resting: u32, qty: u32) -> Rec {
    let (id, aux) = if TRADE_RESTING_IN_AUX {
      (99, resting)
    } else {
      (resting, 99)
    };
    rec(t_us, kind::TRADE, id, aux, side::ASK, 100, qty)
  }

  #[test]
  fn queue_count_size_and_age_follow_adds_cancels_and_fills() {
    let mut t = OrderTracker::default();
    t.apply(&rec(10_000, kind::ADD, 1, 0, side::BID, 100, 5));
    t.apply(&rec(20_000, kind::ADD, 2, 0, side::BID, 100, 3));
    let s = t.at(side::BID, 100).unwrap();
    assert_eq!((s.n, s.qty, s.oldest_us), (2, 8, 10_000));
    assert!(t.at(side::ASK, 100).is_none()); // the same price on the other side is another level

    // a partial cancel keeps the order and reports what was removed and how old it was
    let c = t.apply(&rec(50_000, kind::CANCEL, 1, 0, side::BID, 100, 2));
    assert_eq!(
      c,
      Change::Cancel {
        side: side::BID,
        price: 100,
        qty: 2,
        age_us: 40_000
      }
    );
    let s = t.at(side::BID, 100).unwrap();
    assert_eq!((s.n, s.qty, s.oldest_us), (2, 6, 10_000));

    // cancelling the rest (asking for more than remains) removes it; the queue front moves on
    let c = t.apply(&rec(60_000, kind::CANCEL, 1, 0, side::BID, 100, 99));
    assert_eq!(
      c,
      Change::Cancel {
        side: side::BID,
        price: 100,
        qty: 3,
        age_us: 50_000
      }
    );
    let s = t.at(side::BID, 100).unwrap();
    assert_eq!((s.n, s.qty, s.oldest_us), (1, 3, 20_000));

    // a fill reduces the resting order but is not a cancel; the emptied level disappears
    assert_eq!(t.apply(&trade(70_000, 2, 3)), Change::None);
    assert!(t.at(side::BID, 100).is_none());
    assert_eq!(t.qty_at(side::BID, 100), 0);
  }

  #[test]
  fn unknown_ids_and_other_kinds_change_nothing() {
    let mut t = OrderTracker::default();
    t.apply(&rec(1, kind::ADD, 1, 0, side::BID, 100, 5));
    assert_eq!(
      t.apply(&rec(2, kind::CANCEL, 77, 0, side::BID, 100, 5)),
      Change::None
    );
    assert_eq!(t.apply(&trade(3, 77, 5)), Change::None); // a market order never rested
    assert_eq!(
      t.apply(&rec(5, kind::ADD, 9, 0, side::BID, 100, 0)),
      Change::None
    ); // empty add
    assert_eq!(t.qty_at(side::BID, 100), 5);
  }

  #[test]
  fn a_reused_id_replaces_the_old_order() {
    let mut t = OrderTracker::default();
    t.apply(&rec(1, kind::ADD, 1, 0, side::BID, 100, 5));
    t.apply(&rec(2, kind::ADD, 1, 0, side::ASK, 105, 4));
    assert!(t.at(side::BID, 100).is_none());
    assert_eq!(t.qty_at(side::ASK, 105), 4);
  }
}
