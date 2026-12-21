//! Event tokenisation for next-event pretraining (see docs). One token row per L3 record.
//! State (the book) is exact; targets are bins. The true event must lie inside the range
//! decoded from its own tokens.

use crate::orders::{OrderTracker, OrderView};
use lob_data::{kind, side, Rec};

pub const N_FIELDS: usize = 7;
pub mod f {
  pub const DT: usize = 0;
  pub const CLASS: usize = 1;
  pub const CONT: usize = 2;
  pub const LEVEL: usize = 3;
  pub const POS: usize = 4;
  pub const FULL: usize = 5;
  pub const QTY: usize = 6;
}
pub const NONE: u16 = u16::MAX;
pub const N_CLASS: usize = 6;

/// Monotone bucketing of u64: exact below `exact`, then geometric. `edges[b]` is the smallest
/// value of bin b; the last bin is open-ended. bin() and range() agree by construction.
#[derive(Clone, Debug)]
pub struct Bins {
  edges: Vec<u64>,
}

impl Bins {
  pub fn geometric(exact: u64, per_octave: u32, n: usize) -> Self {
    assert!(exact >= 1 && n as u64 > exact);
    let mut edges: Vec<u64> = (0..exact).collect();
    let mut k = 0u32;
    while edges.len() < n {
      let g = (exact as f64 * 2f64.powf(k as f64 / per_octave as f64)).ceil() as u64;
      edges.push(g.max(edges.last().unwrap() + 1));
      k += 1;
    }
    Self { edges }
  }
  pub fn len(&self) -> usize {
    self.edges.len()
  }
  pub fn bin(&self, v: u64) -> u16 {
    (self.edges.partition_point(|&e| e <= v) - 1) as u16
  }
  /// Inclusive range of values in bin b.
  pub fn range(&self, b: u16) -> (u64, u64) {
    let b = b as usize;
    (
      self.edges[b],
      self.edges.get(b + 1).map_or(u64::MAX, |e| e - 1),
    )
  }
}

#[derive(Clone, Debug)]
pub struct Quant {
  pub dt: Bins,
  pub qty: Bins,
  pub rank: Bins,
  pub pos: Bins,
  deep: Bins,
}

impl Quant {
  pub fn standard() -> Self {
    Self {
      dt: Bins::geometric(4, 6, 160),
      qty: Bins::geometric(16, 4, 44),
      rank: Bins::geometric(16, 2, 28),
      pos: Bins::geometric(8, 2, 24),
      deep: Bins::geometric(1, 2, 12),
    }
  }

  pub fn n_add_level(&self) -> usize {
    57 + self.deep.len()
  }

  /// `a` = ticks by which an add improves its side's touch (negative = behind it).
  pub fn add_level(&self, a: i64) -> u16 {
    if a >= 32 {
      56
    } else if a >= -24 {
      (a + 24) as u16
    } else {
      57 + self.deep.bin((-25 - a) as u64)
    }
  }

  /// Inclusive range of `a` for a token.
  pub fn add_level_range(&self, t: u16) -> (i64, i64) {
    match t {
      0..=55 => (t as i64 - 24, t as i64 - 24),
      56 => (32, i64::MAX),
      _ => {
        let (lo, hi) = self.deep.range(t - 57);
        (-25 - hi.min(1 << 40) as i64, -25 - lo as i64)
      }
    }
  }
}

/// What one event contributes as a prediction target.
#[derive(Clone, Copy, Debug)]
pub struct Target {
  pub tok: [u16; N_FIELDS],
  /// orders and quantity at the level the event acts on, BEFORE the event (0, 0 if it opens one).
  /// Fed to the heads as context: the queue position of a cancel depends on the queue length.
  pub lvl_n: u32,
  pub lvl_qty: u64,
}

pub struct Tokenizer {
  q: Quant,
  book: OrderTracker,
  last_t: u64,
  last_id: Option<u32>,
  ref_mid: f64,
}

fn level_of(b: &OrderTracker, s: u8, p: u32) -> (u32, u64) {
  b.at(s, p).map_or((0, 0), |l| (l.n as u32, l.qty))
}

impl Tokenizer {
  pub fn new(q: Quant, start_mid: u32) -> Self {
    Self {
      q,
      book: OrderTracker::default(),
      last_t: 0,
      last_id: None,
      ref_mid: start_mid as f64,
    }
  }

  pub fn book(&self) -> &OrderTracker {
    &self.book
  }

  fn reference(&self, s: u8) -> i64 {
    self
      .book
      .best(s)
      .map_or(self.ref_mid.round() as i64, |p| p as i64)
  }

  /// Tokenise `r` against the book as it stood BEFORE `r`, then apply `r`.
  pub fn push(&mut self, r: &Rec) -> Result<Target, String> {
    let q = &self.q;
    let mut tok = [NONE; N_FIELDS];
    tok[f::DT] = q.dt.bin(r.t_us.saturating_sub(self.last_t));
    let cont = self.last_id == Some(r.id);
    let mut lvl = (0u32, 0u64);
    match r.kind {
      kind::ADD => {
        if r.qty == 0 {
          return Err("empty add".into());
        }
        let rf = self.reference(r.side);
        let a = if r.side == side::BID {
          r.price as i64 - rf
        } else {
          rf - r.price as i64
        };
        tok[f::CLASS] = r.side as u16;
        tok[f::CONT] = cont as u16;
        tok[f::LEVEL] = q.add_level(a);
        tok[f::QTY] = q.qty.bin(r.qty as u64);
        lvl = level_of(&self.book, r.side, r.price);
        self.book.apply(r);
      }
      kind::CANCEL => {
        let o: OrderView = self
          .book
          .order(r.id)
          .ok_or_else(|| format!("cancel of unknown order {}", r.id))?;
        let whole = r.qty >= o.qty;
        tok[f::CLASS] = 2 + o.side as u16;
        tok[f::LEVEL] = q.rank.bin(o.level_rank as u64);
        tok[f::POS] = q.pos.bin(o.pos as u64);
        tok[f::FULL] = whole as u16;
        if !whole {
          tok[f::QTY] = q.qty.bin(r.qty as u64);
        }
        lvl = level_of(&self.book, o.side, o.price);
        self.book.apply(r);
      }
      kind::TRADE => {
        // TRADE: id = taker, aux = maker (lob-data docs)
        let o = self
          .book
          .order(r.aux)
          .ok_or_else(|| format!("trade against unknown maker {}", r.aux))?;
        if o.side == r.side {
          return Err("maker and taker on the same side".into());
        }
        let full = r.qty >= o.qty;
        tok[f::CLASS] = 4 + r.side as u16;
        tok[f::CONT] = cont as u16;
        tok[f::LEVEL] = q.rank.bin(o.level_rank as u64);
        tok[f::POS] = q.pos.bin(o.pos as u64);
        tok[f::FULL] = full as u16;
        if !full {
          tok[f::QTY] = q.qty.bin(r.qty as u64);
        }
        lvl = level_of(&self.book, o.side, o.price);
        self.book.fill(r.aux, r.qty);
      }
      k => return Err(format!("unknown record kind {k}")),
    }
    self.last_t = r.t_us;
    self.last_id = Some(r.id);
    if let (Some(b), Some(a)) = (self.book.best(side::BID), self.book.best(side::ASK)) {
      self.ref_mid = (b as f64 + a as f64) / 2.0;
    }
    Ok(Target {
      tok,
      lvl_n: lvl.0,
      lvl_qty: lvl.1,
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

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

  #[test]
  fn bins_agree_with_their_ranges() {
    let q = Quant::standard();
    for b in [&q.dt, &q.qty, &q.rank, &q.pos] {
      let mut last = 0;
      for v in (0..200_000u64).chain([u64::MAX / 2, u64::MAX]) {
        let t = b.bin(v);
        let (lo, hi) = b.range(t);
        assert!(lo <= v && v <= hi && t >= last);
        last = t;
      }
    }
    for a in -5000..200 {
      let (lo, hi) = q.add_level_range(q.add_level(a));
      assert!(lo <= a && a <= hi, "a={a}");
    }
  }

  #[test]
  fn tokens_follow_the_book() {
    let mut t = Tokenizer::new(Quant::standard(), 100);
    t.push(&rec(10, kind::ADD, 1, 0, side::BID, 100, 5))
      .unwrap();
    t.push(&rec(20, kind::ADD, 2, 0, side::ASK, 102, 4))
      .unwrap();
    let add = t
      .push(&rec(30, kind::ADD, 3, 0, side::BID, 101, 3))
      .unwrap();
    assert_eq!(add.tok[f::CLASS], 0);
    assert_eq!(add.tok[f::LEVEL], 25); // a = +1: improves the touch (100)
    assert_eq!((add.lvl_n, add.lvl_qty), (0, 0)); // opens a new level

    // seller (id 4) hits the 101 bid: the front of the new best level, fully
    let tr = t
      .push(&rec(40, kind::TRADE, 4, 3, side::ASK, 101, 3))
      .unwrap();
    assert_eq!(tr.tok[f::CLASS], 5);
    assert_eq!(
      (tr.tok[f::LEVEL], tr.tok[f::POS], tr.tok[f::FULL]),
      (0, 0, 1)
    );
    assert_eq!(tr.tok[f::QTY], NONE); // determined by the maker, no loss target
    assert_eq!(tr.tok[f::CONT], 0);
    assert!(t.book().at(side::BID, 101).is_none());

    // the maker is gone: cancelling it is a data error, not a token
    assert!(t
      .push(&rec(50, kind::CANCEL, 3, 0, side::BID, 101, 3))
      .is_err());
    // cancelling the older bid: touch is now 100, level rank 0
    let c = t
      .push(&rec(60, kind::CANCEL, 1, 0, side::BID, 100, 5))
      .unwrap();
    assert_eq!(
      (c.tok[f::CLASS], c.tok[f::LEVEL], c.tok[f::FULL]),
      (2, 0, 1)
    );
  }
}
