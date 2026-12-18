use lob_core::{Book, Price, Side};

/// Total resting quantity at one price level.
///
/// The queue-reactive model needs this. Use whatever accessor you already use to
/// build `Snapshot.bids` / `Snapshot.asks` and return the quantity for `price` on `side`
/// (0 if the level is empty). Example, if your book exposes a ladder iterator:
///
///   book.levels(side).find(|(p, _)| *p == price).map_or(0, |(_, q)| q)
///
/// Only the queue-reactive model calls this; the other models work without it.
pub fn level_qty(_book: &Book, _side: Side, _price: Price) -> u64 {
  unimplemented!("lob-sim/src/depth.rs: wire level_qty to your Book's per-level quantity")
}
