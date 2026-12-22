//! On-disk format for synthetic L3 data. One directory per episode:
//!
//!   manifest.json   what was run (model, config, seed, versions) and a health verdict
//!   events.bin      L3 events, fixed 32-byte records, little-endian
//!   latents.bin     rows of f64: time in seconds, then the observed and hidden columns
//!                   named in `manifest.latent_names`, sampled on a fixed grid
//!
//! The event stream starts from an EMPTY book at t = 0 and includes the warm-up, so
//! replaying it from the start reconstructs the exact book at any time. Training code
//! should skip samples before `manifest.warmup_s`.

pub mod replay;
pub use replay::{BookReplay, Level};

use bytemuck::{Pod, Zeroable};
use lob_core::{Event, Side};
use lob_proto::ModelConfig;
use serde::{Deserialize, Serialize};
use std::{
  fs::{self, File},
  io::{self, BufWriter, Write},
  path::{Path, PathBuf},
};

pub const FORMAT_VERSION: u32 = 1;
pub const EVENTS_FILE: &str = "events.bin";
pub const LATENTS_FILE: &str = "latents.bin";
pub const MANIFEST_FILE: &str = "manifest.json";

#[cfg(not(target_endian = "little"))]
compile_error!("lob-data files are little-endian; this target is not");

pub mod kind {
  /// A limit order (or the unfilled remainder of one) starts resting.
  pub const ADD: u8 = 0;
  /// A resting order is removed.
  pub const CANCEL: u8 = 1;
  /// One fill between an aggressive (taker) order and a resting (maker) order.
  pub const TRADE: u8 = 2;
}

pub mod side {
  pub const BID: u8 = 0;
  pub const ASK: u8 = 1;
}

/// One L3 event.
///
/// | kind   | id       | aux      | side        | price       | qty                 |
/// |--------|----------|----------|-------------|-------------|---------------------|
/// | ADD    | order    | 0        | order side  | limit price | resting quantity    |
/// | CANCEL | order    | 0        | order side  | resting px  | quantity removed    |
/// | TRADE  | taker id | maker id | taker side  | trade price | quantity filled     |
///
/// Order ids are unique within an episode. A market order produces only TRADE records;
/// a limit order that crosses produces TRADEs, then an ADD for any remainder.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Rec {
  pub t_us: u64,
  pub id: u32,
  pub aux: u32,
  pub price: u32,
  pub qty: u32,
  pub kind: u8,
  pub side: u8,
  pub _pad: [u8; 6],
}
const _: () = assert!(std::mem::size_of::<Rec>() == 32);

fn side_code(s: Side) -> u8 {
  match s {
    Side::Bid => side::BID,
    Side::Ask => side::ASK,
  }
}

fn id32(id: u64) -> u32 {
  u32::try_from(id).expect("order id does not fit in u32")
}

impl Rec {
  pub fn from_event(t_us: u64, e: &Event) -> Rec {
    let z = Rec {
      t_us,
      id: 0,
      aux: 0,
      price: 0,
      qty: 0,
      kind: 0,
      side: 0,
      _pad: [0; 6],
    };
    match *e {
      Event::Rested {
        id,
        side,
        price,
        quantity,
      } => Rec {
        kind: kind::ADD,
        id: id32(id),
        side: side_code(side),
        price,
        qty: quantity,
        ..z
      },
      Event::Cancelled {
        id,
        side,
        price,
        quantity,
      } => Rec {
        kind: kind::CANCEL,
        id: id32(id),
        side: side_code(side),
        price,
        qty: quantity,
        ..z
      },
      Event::Trade {
        maker,
        taker,
        price,
        quantity,
        taker_side,
      } => Rec {
        kind: kind::TRADE,
        id: id32(taker),
        aux: id32(maker),
        side: side_code(taker_side),
        price,
        qty: quantity,
        ..z
      },
    }
  }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Health {
  pub ok: bool,
  pub issues: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Manifest {
  pub format_version: u32,
  pub generator_version: String,
  pub episode: u64,
  pub seed: u64,
  pub config: ModelConfig,
  pub warmup_s: f64,
  /// length of the window after the warm-up
  pub duration_s: f64,
  pub max_price: u32,
  pub start_mid: u32,
  pub n_events: u64,
  pub n_trades: u64,
  /// largest order id used
  pub n_orders: u64,
  pub latent_period_us: u64,
  /// columns after the leading time column (time in seconds)
  pub latent_names: Vec<String>,
  pub latent_rows: u64,
  pub health: Health,
}

pub struct EpisodeWriter {
  dir: PathBuf,
  events: BufWriter<File>,
  latents: BufWriter<File>,
  n_events: u64,
  n_rows: u64,
}

impl EpisodeWriter {
  pub fn create(dir: &Path) -> io::Result<Self> {
    fs::create_dir_all(dir)?;
    Ok(Self {
      dir: dir.to_path_buf(),
      events: BufWriter::with_capacity(1 << 20, File::create(dir.join(EVENTS_FILE))?),
      latents: BufWriter::new(File::create(dir.join(LATENTS_FILE))?),
      n_events: 0,
      n_rows: 0,
    })
  }

  pub fn event(&mut self, r: &Rec) -> io::Result<()> {
    self.n_events += 1;
    self.events.write_all(bytemuck::bytes_of(r))
  }

  /// One latent row: time in seconds, then the columns.
  pub fn latent_row(&mut self, row: &[f64]) -> io::Result<()> {
    self.n_rows += 1;
    self.latents.write_all(bytemuck::cast_slice(row))
  }

  pub fn n_events(&self) -> u64 {
    self.n_events
  }
  pub fn n_rows(&self) -> u64 {
    self.n_rows
  }

  pub fn finish(mut self, manifest: &Manifest) -> io::Result<()> {
    self.events.flush()?;
    self.latents.flush()?;
    let json = serde_json::to_vec_pretty(manifest).map_err(io::Error::other)?;
    fs::write(self.dir.join(MANIFEST_FILE), json)
  }
}

/// Read only the manifest (cheap: no events). Checks the format version.
pub fn read_manifest(dir: &Path) -> io::Result<Manifest> {
  let manifest: Manifest =
    serde_json::from_slice(&fs::read(dir.join(MANIFEST_FILE))?).map_err(io::Error::other)?;
  if manifest.format_version != FORMAT_VERSION {
    return Err(io::Error::other(format!(
      "unsupported format version {} (expected {FORMAT_VERSION})",
      manifest.format_version
    )));
  }
  Ok(manifest)
}

/// A whole episode in memory.
pub struct Episode {
  pub manifest: Manifest,
  pub events: Vec<Rec>,
  /// row-major, `cols()` values per row
  pub latents: Vec<f64>,
}

/// Read a file that must hold exactly `rows * row_bytes` bytes.
fn read_sized(path: &Path, rows: u64, row_bytes: usize) -> io::Result<Vec<u8>> {
  let bytes = fs::read(path)?;
  if rows.checked_mul(row_bytes as u64) != Some(bytes.len() as u64) {
    return Err(io::Error::new(
      io::ErrorKind::InvalidData,
      format!(
        "{}: {} bytes, expected {rows} rows of {row_bytes}",
        path.display(),
        bytes.len()
      ),
    ));
  }
  Ok(bytes)
}

impl Episode {
  pub fn load(dir: &Path) -> io::Result<Self> {
    let manifest = read_manifest(dir)?;
    // pod_collect_to_vec copes with the byte buffer not being 8-byte aligned
    let events = bytemuck::pod_collect_to_vec::<u8, Rec>(&read_sized(
      &dir.join(EVENTS_FILE),
      manifest.n_events,
      std::mem::size_of::<Rec>(),
    )?);
    let latents = bytemuck::pod_collect_to_vec::<u8, f64>(&read_sized(
      &dir.join(LATENTS_FILE),
      manifest.latent_rows,
      (manifest.latent_names.len() + 1) * std::mem::size_of::<f64>(),
    )?);
    Ok(Self {
      manifest,
      events,
      latents,
    })
  }

  /// Columns per latent row, including the leading time column.
  pub fn cols(&self) -> usize {
    self.manifest.latent_names.len() + 1
  }

  pub fn latent_row(&self, i: usize) -> &[f64] {
    let c = self.cols();
    &self.latents[i * c..(i + 1) * c]
  }

  pub fn warmup_us(&self) -> u64 {
    (self.manifest.warmup_s * 1e6) as u64
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("lob-data-test-{name}-{}", std::process::id()))
  }

  #[test]
  fn round_trip() {
    let dir = temp("rt");
    let mut w = EpisodeWriter::create(&dir).unwrap();
    let e = Event::Trade {
      maker: 7,
      taker: 9,
      price: 50_001,
      quantity: 3,
      taker_side: Side::Ask,
    };
    let r = Rec::from_event(1_234, &e);
    w.event(&r).unwrap();
    w.latent_row(&[0.5, 1.0, 2.0]).unwrap();
    let m = Manifest {
      format_version: FORMAT_VERSION,
      generator_version: "test".into(),
      episode: 0,
      seed: 1,
      config: ModelConfig::default(),
      warmup_s: 0.0,
      duration_s: 1.0,
      max_price: 100_000,
      start_mid: 50_000,
      n_events: 1,
      n_trades: 1,
      n_orders: 9,
      latent_period_us: 100_000,
      latent_names: vec!["a".into(), "b".into()],
      latent_rows: 1,
      health: Health {
        ok: true,
        issues: vec![],
      },
    };
    w.finish(&m).unwrap();

    let ep = Episode::load(&dir).unwrap();
    assert_eq!(ep.events, vec![r]);
    assert_eq!(
      (r.id, r.aux, r.side, r.kind),
      (9, 7, side::ASK, kind::TRADE)
    );
    assert_eq!(ep.latent_row(0), &[0.5, 1.0, 2.0]);

    let path = dir.join(EVENTS_FILE);
    let good = fs::read(&path).unwrap();
    fs::write(&path, &good[..good.len() - 1]).unwrap();
    assert!(Episode::load(&dir).is_err());
    let _ = fs::remove_dir_all(dir);
  }
}
