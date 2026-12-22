//! Rebuild the order book from an L3 event stream. Also an integrity check:
//! every event must be consistent with the state built so far.

use crate::{kind, side, Rec};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Level {
  pub qty: u64,
  pub orders: u32,
}

#[derive(Default)]
pub struct BookReplay {
  /// id -> (side, price, remaining quantity)
  orders: HashMap<u32, (u8, u32, u32)>,
  bids: BTreeMap<u32, Level>,
  asks: BTreeMap<u32, Level>,
  /// Events that did not fit the book state (unknown order, wrong price, overfill...).
  /// Should stay 0 for a healthy log.
  pub errors: u64,
}

impl BookReplay {
  pub fn new() -> Self {
    Self::default()
  }

  pub fn n_orders(&self) -> usize {
    self.orders.len()
  }

  pub fn best_bid(&self) -> Option<(u32, Level)> {
    self.bids.iter().next_back().map(|(p, l)| (*p, *l))
  }

  pub fn best_ask(&self) -> Option<(u32, Level)> {
    self.asks.iter().next().map(|(p, l)| (*p, *l))
  }

  /// The `n` best populated levels on one side (`side::BID` or `side::ASK`), best first.
  pub fn depth(&self, s: u8, n: usize) -> Vec<(u32, Level)> {
    if s == side::BID {
      self
        .bids
        .iter()
        .rev()
        .take(n)
        .map(|(p, l)| (*p, *l))
        .collect()
    } else {
      self.asks.iter().take(n).map(|(p, l)| (*p, *l)).collect()
    }
  }

  fn add(&mut self, s: u8, price: u32, qty: u32) {
    let lv = if s == side::BID {
      &mut self.bids
    } else {
      &mut self.asks
    };
    let l = lv.entry(price).or_default();
    l.qty += qty as u64;
    l.orders += 1;
  }

  /// Remove `qty` from a level; `whole` = an order left the level entirely.
  fn take(&mut self, s: u8, price: u32, qty: u32, whole: bool) {
    let lv = if s == side::BID {
      &mut self.bids
    } else {
      &mut self.asks
    };
    let mut empty = false;
    match lv.get_mut(&price) {
      Some(l) => {
        l.qty = l.qty.saturating_sub(qty as u64);
        if whole {
          l.orders = l.orders.saturating_sub(1);
        }
        empty = l.orders == 0;
      }
      None => self.errors += 1,
    }
    if empty {
      lv.remove(&price);
    }
  }

  pub fn apply(&mut self, r: &Rec) {
    match r.kind {
      kind::ADD => {
        if self.orders.contains_key(&r.id) {
          self.errors += 1;
          return;
        }
        self.orders.insert(r.id, (r.side, r.price, r.qty));
        self.add(r.side, r.price, r.qty);
      }
      kind::CANCEL => match self.orders.get_mut(&r.id) {
        Some(o) => {
          let (s, p) = (o.0, o.1);
          if s != r.side || p != r.price || r.qty > o.2 {
            self.errors += 1;
          }
          let removed = r.qty.min(o.2);
          o.2 -= removed;
          let whole = o.2 == 0;
          if whole {
            self.orders.remove(&r.id);
          }
          self.take(s, p, removed, whole);
        }
        None => self.errors += 1,
      },
      kind::TRADE => match self.orders.get_mut(&r.aux) {
        Some(o) => {
          let (s, p) = (o.0, o.1);
          // the maker sits on the opposite side of the taker, at the trade price
          if p != r.price || s == r.side || r.qty > o.2 {
            self.errors += 1;
          }
          let fill = r.qty.min(o.2);
          o.2 -= fill;
          let whole = o.2 == 0;
          if whole {
            self.orders.remove(&r.aux);
          }
          self.take(s, p, fill, whole);
        }
        None => self.errors += 1,
      },
      _ => self.errors += 1,
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn rec(kind: u8, id: u32, aux: u32, side: u8, price: u32, qty: u32) -> Rec {
    Rec {
      t_us: 0,
      id,
      aux,
      price,
      qty,
      kind,
      side,
      _pad: [0; 6],
    }
  }

  #[test]
  fn replays_add_trade_cancel() {
    let mut b = BookReplay::new();
    b.apply(&rec(kind::ADD, 1, 0, side::BID, 100, 5));
    b.apply(&rec(kind::ADD, 2, 0, side::ASK, 102, 4));
    // buyer (id 3) takes 3 of the ask
    b.apply(&rec(kind::TRADE, 3, 2, side::BID, 102, 3));
    assert_eq!(b.best_ask(), Some((102, Level { qty: 1, orders: 1 })));
    b.apply(&rec(kind::CANCEL, 1, 0, side::BID, 100, 5));
    assert_eq!(b.best_bid(), None);
    assert_eq!(b.errors, 0);
    // cancelling again is an error
    b.apply(&rec(kind::CANCEL, 1, 0, side::BID, 100, 5));
    assert_eq!(b.errors, 1);
  }
}
