//! Run one headless episode and write it to disk.

use lob_core::{Book, Event, Price, Side};
use lob_data::{kind, EpisodeWriter, Health, Manifest, Rec, FORMAT_VERSION};
use lob_proto::ModelConfig;
use lob_sim::build;
use std::{
  io::{self, Write},
  path::Path,
};

pub const MAX_PRICE: Price = 100_000;
pub const START_MID: Price = 50_000;
const ORDER_CAP: usize = 1 << 16;

/// Latent columns observed from the book itself (NaN when a side is empty).
const OBS_NAMES: [&str; 3] = ["obs_mid", "obs_spread", "obs_imbalance5"];

#[derive(Clone)]
pub struct EpisodeSpec {
  pub index: u64,
  pub seed: u64,
  pub config: ModelConfig,
  pub warmup_s: f64,
  pub duration_s: f64,
  pub latent_hz: u32,
}

fn observe(book: &Book, bids: &mut Vec<(Price, u64)>, asks: &mut Vec<(Price, u64)>) -> [f64; 3] {
  book.depth(Side::Bid, 5, bids);
  book.depth(Side::Ask, 5, asks);
  match (bids.first(), asks.first()) {
    (Some(b), Some(a)) => {
      let (sb, sa): (u64, u64) = (
        bids.iter().map(|x| x.1).sum(),
        asks.iter().map(|x| x.1).sum(),
      );
      [
        (b.0 as f64 + a.0 as f64) * 0.5,
        a.0 as f64 - b.0 as f64,
        (sb as f64 - sa as f64) / ((sb + sa) as f64).max(1.0),
      ]
    }
    _ => [f64::NAN; 3],
  }
}

/// Running health statistics over the recorded window (after the warm-up).
#[derive(Default)]
struct Watch {
  rows: u64,
  empty_rows: u64,
  trades: u64,
  mid_min: f64,
  mid_max: f64,
  spread_max: f64,
}

impl Watch {
  fn new() -> Self {
    Self {
      mid_min: f64::MAX,
      mid_max: f64::MIN,
      ..Default::default()
    }
  }

  fn row(&mut self, obs: &[f64; 3]) {
    self.rows += 1;
    if obs[0].is_nan() {
      self.empty_rows += 1;
    } else {
      self.mid_min = self.mid_min.min(obs[0]);
      self.mid_max = self.mid_max.max(obs[0]);
      self.spread_max = self.spread_max.max(obs[1]);
    }
  }

  fn verdict(&self, duration_s: f64) -> Health {
    let mut issues = Vec::new();
    let rate = self.trades as f64 / duration_s.max(1e-9);
    if rate < 0.5 {
      issues.push(format!("too few trades ({rate:.2}/s)"));
    }
    let empty = self.empty_rows as f64 / self.rows.max(1) as f64;
    if empty > 0.05 {
      issues.push(format!(
        "a side of the book was empty {:.0}% of the time",
        empty * 100.0
      ));
    }
    if self.rows > self.empty_rows {
      if self.mid_min < 0.05 * MAX_PRICE as f64 || self.mid_max > 0.95 * MAX_PRICE as f64 {
        issues.push("price reached the edge of the price grid".into());
      }
      if self.spread_max > 500.0 {
        issues.push(format!("spread blew out to {} ticks", self.spread_max));
      }
    }
    Health {
      ok: issues.is_empty(),
      issues,
    }
  }
}

pub fn run_episode(spec: &EpisodeSpec, dir: &Path) -> io::Result<Manifest> {
  let mut w = EpisodeWriter::create(dir)?;
  let mut parents = std::io::BufWriter::new(std::fs::File::create(dir.join("parents.csv"))?);
  let mut book = Book::new(MAX_PRICE, ORDER_CAP);
  let mut model = build(spec.seed, &spec.config, START_MID);

  let mut events: Vec<Event> = Vec::with_capacity(64);
  let (mut bids, mut asks) = (Vec::with_capacity(8), Vec::with_capacity(8));
  let mut hidden: Vec<(&'static str, f64)> = Vec::new();
  let mut row: Vec<f64> = Vec::new();
  let mut names: Vec<String> = Vec::new();

  let total_s = spec.warmup_s + spec.duration_s;
  let warmup_us = (spec.warmup_s * 1e6) as u64;
  let total_us = (total_s * 1e6) as u64;
  let period_us = ((1e6 / spec.latent_hz.max(1) as f64).round() as u64).max(1);

  let (mut sim_t, mut next_row_us) = (0.0f64, 0u64);
  let (mut n_trades, mut max_id) = (0u64, 0u64);
  let mut watch = Watch::new();

  while sim_t < total_s {
    let obs = observe(&book, &mut bids, &mut asks);
    hidden.clear();
    model.latents(&book, &mut hidden);
    events.clear();
    sim_t += model.step(&mut book, &mut events).max(1e-9);
    if let Some((order, parent)) = model.take_child() {
      writeln!(parents, "{order},{parent}")?;
    }
    let t_us = (sim_t * 1e6) as u64;

    for e in &events {
      let r = Rec::from_event(t_us, e);
      if r.kind == kind::TRADE {
        n_trades += 1;
        if t_us >= warmup_us {
          watch.trades += 1;
        }
      }
      max_id = max_id.max(r.id as u64).max(r.aux as u64);
      w.event(&r)?;
    }

    // latent rows on a fixed grid; a row before this step's time shows the state
    // before the step (`obs` and `hidden` were sampled above)
    while next_row_us < t_us.min(total_us) {
      row.clear();
      row.push(next_row_us as f64 * 1e-6);
      row.extend_from_slice(&obs);
      row.extend(hidden.iter().map(|h| h.1));
      if names.is_empty() {
        names.extend(OBS_NAMES.iter().map(|s| s.to_string()));
        names.extend(hidden.iter().map(|h| h.0.to_string()));
      }
      debug_assert_eq!(row.len(), names.len() + 1);
      w.latent_row(&row)?;
      if next_row_us >= warmup_us {
        watch.row(&obs);
      }
      next_row_us += period_us;
    }
  }
  parents.flush()?;

  let manifest = Manifest {
    format_version: FORMAT_VERSION,
    generator_version: env!("CARGO_PKG_VERSION").to_string(),
    episode: spec.index,
    seed: spec.seed,
    config: spec.config.clone(),
    warmup_s: spec.warmup_s,
    duration_s: spec.duration_s,
    max_price: MAX_PRICE,
    start_mid: START_MID,
    n_events: w.n_events(),
    n_trades,
    n_orders: max_id,
    latent_period_us: period_us,
    latent_names: names,
    latent_rows: w.n_rows(),
    health: watch.verdict(spec.duration_s),
  };
  w.finish(&manifest)?;
  Ok(manifest)
}

#[cfg(test)]
mod tests {
  use super::*;
  use lob_proto::ModelKind;

  #[test]
  fn same_seed_gives_identical_files() {
    let base = std::env::temp_dir().join(format!("lob-gen-test-{}", std::process::id()));
    for kind in ModelKind::ALL {
      let spec = EpisodeSpec {
        index: 0,
        seed: 7,
        config: ModelConfig::new(kind),
        warmup_s: 1.0,
        duration_s: 3.0,
        latent_hz: 10,
      };
      let (a, b) = (
        base.join(format!("{kind:?}-a")),
        base.join(format!("{kind:?}-b")),
      );
      let ma = run_episode(&spec, &a).unwrap();
      run_episode(&spec, &b).unwrap();
      assert!(ma.n_events > 0, "{kind:?} produced no events");
      if kind != ModelKind::QueueReactive {
        assert!(
          ma.latent_names.len() > OBS_NAMES.len(),
          "{kind:?} recorded no hidden state"
        );
      }
      assert_eq!(
        std::fs::read(a.join("events.bin")).unwrap(),
        std::fs::read(b.join("events.bin")).unwrap(),
        "{kind:?} is not deterministic"
      );
    }
    let _ = std::fs::remove_dir_all(base);
  }
}

#[cfg(test)]
mod replay_tests {
  use super::*;
  use lob_data::{kind, BookReplay, Episode};
  use lob_proto::ModelKind;

  /// The strongest test of the logger: replaying the events into a fresh book must
  /// never hit an inconsistency or produce a crossed book.
  #[test]
  fn logs_replay_cleanly() {
    let base = std::env::temp_dir().join(format!("lob-gen-replay-{}", std::process::id()));
    for mk in ModelKind::ALL {
      let spec = EpisodeSpec {
        index: 0,
        seed: 11,
        config: ModelConfig::new(mk),
        warmup_s: 2.0,
        duration_s: 5.0,
        latent_hz: 10,
      };
      let dir = base.join(format!("{mk:?}"));
      run_episode(&spec, &dir).unwrap();
      let ep = Episode::load(&dir).unwrap();
      let mut rp = BookReplay::new();
      let mut crossed = 0;
      for r in &ep.events {
        rp.apply(r);
        if r.kind == kind::ADD {
          if let (Some(b), Some(a)) = (rp.best_bid(), rp.best_ask()) {
            if b.0 >= a.0 {
              crossed += 1;
            }
          }
        }
      }
      assert_eq!(rp.errors, 0, "{mk:?}: inconsistent events");
      assert_eq!(crossed, 0, "{mk:?}: crossed book");
    }
    let _ = std::fs::remove_dir_all(base);
  }
}
