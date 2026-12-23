//! Market models. Each one turns the current book into the next event.
//! The server owns one `Box<dyn Model>`; the UI never sees this crate, only the
//! parameter schema in `lob-proto::model`.

mod agents;
mod draw;
mod hawkes;
mod metaorder;
mod queue_reactive;
mod stylized;

pub use agents::Agents;
pub use draw::Draw;
pub use hawkes::Hawkes;
pub use queue_reactive::QueueReactive;
pub use stylized::Stylized;

use lob_core::*;
use lob_proto::{ModelConfig, ModelKind};

pub trait Model: Send {
  /// Advance one step, pushing book events into `out`. Returns elapsed simulated seconds.
  /// A step may emit no event at all (e.g. a rejected thinning candidate).
  fn step(&mut self, book: &mut Book, out: &mut Vec<Event>) -> f64;

  /// Apply new parameter values to the running model, keeping its internal state.
  /// The `kind` is unchanged; a different kind means building a new model.
  fn configure(&mut self, cfg: &ModelConfig);

  /// Hidden state, for data generation: push `(name, value)` pairs, always the same
  /// names in the same order. Models with no hidden state leave this empty.
  fn latents(&self, _book: &Book, _out: &mut Vec<(&'static str, f64)>) {}

  /// (order id, parent id) of the child order sent in the last step, if any.
  fn take_child(&mut self) -> Option<(u64, u64)> {
    None
  }
}

pub(crate) fn mid_of(book: &Book, last_mid2: Price) -> f64 {
  match (book.best_bid(), book.best_ask()) {
    (Some(b), Some(a)) => (a + b) as f64 * 0.5,
    _ => last_mid2 as f64 * 0.5,
  }
}

pub fn build(seed: u64, cfg: &ModelConfig, start_mid: Price) -> Box<dyn Model> {
  match cfg.kind {
    ModelKind::Stylized => Box::new(Stylized::new(seed, cfg, start_mid)),
    ModelKind::Hawkes => Box::new(Hawkes::new(seed, cfg, start_mid)),
    ModelKind::Agents => Box::new(Agents::new(seed, cfg, start_mid)),
    ModelKind::QueueReactive => Box::new(QueueReactive::new(seed, cfg, start_mid)),
  }
}
