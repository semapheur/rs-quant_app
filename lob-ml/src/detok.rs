//! Inverse of `tokens.rs`: tokens -> L3 records against a live book. Binned values are drawn
//! uniformly inside the bin, restricted to what the book allows. Open-ended bins are capped.

use crate::rng::Rng;
use crate::tokens::{f, Bins, Target, Tokenizer, NONE, N_FIELDS};
use lob_data::{kind, side, Rec};

/// Why a sampled event is impossible in the current book. Nothing was changed.
pub type Reject = &'static str;

/// Result of the first stage: where the event acts, and that level's occupancy before it.
#[derive(Clone, Copy, Debug)]
pub struct Chosen {
  pub class: u16,
  /// side of the book acted on (the maker's side for a trade)
  pub side: u8,
  pub price: u32,
  pub lvl_n: u32,
  pub lvl_qty: u64,
}

#[derive(Clone)]
pub struct Detokenizer {
  tk: Tokenizer,
  t_us: u64,
}

/// Uniform integer in [lo, hi] intersected with [min, max].
fn draw(rng: &mut Rng, (lo, hi): (i64, i64), min: i64, max: i64) -> Result<i64, Reject> {
  let (lo, hi) = (lo.max(min), hi.min(max));
  if lo > hi {
    return Err("the bin has no value the book allows");
  }
  Ok(lo + rng.below((hi - lo) as usize + 1) as i64)
}

/// Range of a token; the open last bin is capped at about twice its lower edge.
fn span(b: &Bins, t: u16) -> Result<(i64, i64), Reject> {
  if t as usize >= b.len() {
    return Err("token out of range");
  }
  let (lo, hi) = b.range(t);
  let hi = if t as usize + 1 == b.len() {
    2 * lo + 1
  } else {
    hi
  };
  Ok((lo as i64, hi as i64))
}

impl Detokenizer {
  /// Continue from a tokenizer that has read the prompt. `t_us` is the last prompt event's time.
  pub fn new(tk: Tokenizer, t_us: u64) -> Self {
    Self { tk, t_us }
  }

  pub fn tokenizer(&self) -> &Tokenizer {
    &self.tk
  }

  pub fn resolve(&self, class: u16, level: u16, rng: &mut Rng) -> Result<Chosen, Reject> {
    let book = &self.tk.book;
    let (s, price) = match class {
      0 | 1 => {
        let s = class as u8;
        let q = &self.tk.q;
        if level as usize >= q.n_add_level() {
          return Err("token out of range");
        }
        let (mut lo, mut hi) = q.add_level_range(level);
        // cap the two open-ended classes: "32 or more" and the deepest bin
        if level == 56 {
          hi = 64;
        }
        if level as usize + 1 == q.n_add_level() {
          lo = lo.max(2 * hi);
        }
        let rf = self.tk.reference(s);
        // a resting order needs a positive price and must not cross the other side
        let (min, max) = if s == side::BID {
          let ask = book
            .best(side::ASK)
            .map_or(u32::MAX as i64, |p| p as i64 - 1);
          (1 - rf, ask - rf)
        } else {
          let bid = book.best(side::BID).map_or(1, |p| p as i64 + 1);
          (rf - u32::MAX as i64, rf - bid)
        };
        let a = draw(rng, (lo, hi), min, max)?;
        (s, if s == side::BID { rf + a } else { rf - a } as u32)
      }
      2..=5 => {
        // cancel: the order's side. trade: the side opposite the taker
        let s = if class < 4 {
          (class - 2) as u8
        } else {
          (5 - class) as u8
        };
        let n = book.n_levels(s) as i64;
        let rank = draw(rng, span(&self.tk.q.rank, level)?, 0, n - 1)?;
        let p = book
          .price_at_rank(s, rank as usize)
          .ok_or("no such level")?;
        (s, p)
      }
      _ => return Err("unknown class"),
    };
    let (lvl_n, lvl_qty) = book.at(s, price).map_or((0, 0), |l| (l.n as u32, l.qty));
    Ok(Chosen {
      class,
      side: s,
      price,
      lvl_n,
      lvl_qty,
    })
  }

  /// Build the event, apply it, and return it with its canonical tokens (feed THOSE back to
  /// the model). `c` must come from `resolve` on the current state. Fields that do not apply
  /// to the class are ignored.
  pub fn complete(
    &mut self,
    c: Chosen,
    tok: &[u16; N_FIELDS],
    rng: &mut Rng,
  ) -> Result<(Rec, Target), Reject> {
    let q = &self.tk.q;
    let dt = draw(rng, span(&q.dt, tok[f::DT])?, 0, i64::MAX)?;
    let t_us = self.t_us + dt as u64;
    let fresh = self.tk.max_id.checked_add(1).ok_or("order ids exhausted")?;
    let cont = || match tok[f::CONT] {
      0 => Ok(false),
      1 => Ok(true),
      _ => Err("cont must be 0 or 1"),
    };
    let mut r = Rec {
      t_us,
      id: 0,
      aux: 0,
      price: c.price,
      qty: 0,
      kind: 0,
      side: 0,
      _pad: [0; 6],
    };

    if c.class < 2 {
      r.kind = kind::ADD;
      r.side = c.side;
      r.id = if cont()? {
        // the resting remainder of the order that just traded, on the same side
        let id = self.tk.last_id.ok_or("nothing to continue")?;
        if self.tk.last_class != 4 + c.class || self.tk.book.order(id).is_some() {
          return Err("an add can only continue its own fills");
        }
        id
      } else {
        fresh
      };
      r.qty = draw(rng, span(&q.qty, tok[f::QTY])?, 1, u32::MAX as i64)? as u32;
    } else {
      let pos = draw(rng, span(&q.pos, tok[f::POS])?, 0, c.lvl_n as i64 - 1)?;
      let book = &self.tk.book;
      let id = book
        .id_at(c.side, c.price, pos as usize)
        .ok_or("no order there")?;
      let have = book.order(id).ok_or("no order there")?.qty;
      r.qty = match tok[f::FULL] {
        1 => have,
        0 => draw(rng, span(&q.qty, tok[f::QTY])?, 1, have as i64 - 1)? as u32,
        _ => return Err("full must be 0 or 1"),
      };
      if c.class < 4 {
        r.kind = kind::CANCEL;
        r.side = c.side;
        r.id = id;
      } else {
        r.kind = kind::TRADE;
        r.side = (c.class - 4) as u8; // taker side
        r.aux = id; // maker
        r.id = if cont()? {
          if self.tk.last_class != c.class {
            return Err("a fill can only continue fills of the same side");
          }
          self.tk.last_id.ok_or("nothing to continue")?
        } else {
          fresh
        };
      }
    }

    let target = self
      .tk
      .push(&r)
      .map_err(|_| "the tokenizer refused the event")?;
    self.t_us = t_us;
    Ok((r, target))
  }

  /// Both stages at once, for tokens that are already known.
  #[allow(dead_code)]
  pub fn decode(&mut self, tok: &[u16; N_FIELDS], rng: &mut Rng) -> Result<(Rec, Target), Reject> {
    if tok[f::CLASS] == NONE {
      return Err("class is missing");
    }
    let c = self.resolve(tok[f::CLASS], tok[f::LEVEL], rng)?;
    self.complete(c, tok, rng)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::tokens::Quant;
  use lob_data::BookReplay;

  /// Random tokens: every accepted event must replay cleanly, never cross the book, and
  /// re-tokenise (from scratch) to exactly the tokens the detokenizer reported.
  #[test]
  fn generated_events_are_valid_and_round_trip() {
    let empty = Tokenizer::new(Quant::standard(), 1000);
    let mut d = Detokenizer::new(empty.clone(), 0);
    let (mut again, mut book) = (empty, BookReplay::new());
    let mut rng = Rng::new(7);
    let mut seen = [0usize; 6];
    for _ in 0..20_000 {
      let class = rng.below(6) as u16;
      let level = if class < 2 {
        18 + rng.below(10)
      } else {
        rng.below(3)
      };
      let tok = [
        rng.below(40) as u16,
        class,
        rng.below(2) as u16,
        level as u16,
        rng.below(3) as u16,
        rng.below(2) as u16,
        1 + rng.below(20) as u16,
      ];
      let Ok((r, target)) = d.decode(&tok, &mut rng) else {
        continue;
      };
      seen[class as usize] += 1;
      assert_eq!(target.tok[f::DT], tok[f::DT]);
      assert_eq!(target.tok[f::LEVEL], tok[f::LEVEL]);
      assert_eq!(again.push(&r).unwrap().tok, target.tok);
      book.apply(&r);
      assert_eq!(book.errors, 0, "{r:?}");
      if let (Some(b), Some(a)) = (book.best_bid(), book.best_ask()) {
        assert!(b.0 < a.0, "crossed book after {r:?}");
      }
    }
    assert!(seen.iter().all(|&n| n > 20), "{seen:?}");
  }

  #[test]
  fn a_rejected_event_changes_nothing() {
    let mut d = Detokenizer::new(Tokenizer::new(Quant::standard(), 100), 0);
    let mut rng = Rng::new(1);
    // a cancel on an empty book
    assert!(d.decode(&[0, 2, NONE, 0, 0, 1, NONE], &mut rng).is_err());
    assert_eq!(d.t_us, 0);
    // the first add still gets id 1
    let (r, _) = d.decode(&[2, 0, 0, 24, NONE, NONE, 5], &mut rng).unwrap();
    assert_eq!((r.id, r.t_us, r.price, r.qty), (1, 2, 100, 5));
  }
}
