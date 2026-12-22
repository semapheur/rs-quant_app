//! Next-event model: a causal SSM over one position per L3 event, with factorised heads.
//!
//! Input at position k:  sum of field embeddings of event k + Linear(book context after k).
//! Output at position k: distribution of event k+1, one head per field, in the order
//!   DT -> CLASS -> CONT -> LEVEL -> POS -> FULL -> QTY.
//! Head f is conditioned on h_k and the TRUE earlier fields of event k+1 (teacher forcing).
//! The level context of event k+1 (orders and size at the level it acts on) enters only AFTER
//! LEVEL, because it is determined by LEVEL: giving it earlier would leak the target.
//! Loss: cross-entropy in bits per field, masked where a field does not apply.

use crate::arch::{ArchSpec, LayerSpec};
use crate::blocks::{Block, BlockState};
use crate::dataset::{Dataset, Sample, Split};
use crate::engine::Runtime;
use crate::feature::SwigluBlock;
use crate::features::N_FEATURES;
use crate::model::{f32_tensor, scalar, to_vec, NetCfg};
use crate::orders::OrderTracker;
use crate::rng::Rng;
use crate::ssd::{SsdBlock, SsdOpts};
use crate::tokens::{f, Quant, Tokenizer, NONE, N_CLASS, N_FIELDS};
use crate::train::{
  adam, check_finite, eval_sets, eval_view, lr_at, prepare, save_run, EvalView, Prep, TrainCfg,
};
use crate::{
  meta::Fnv,
  probe::{self, Embedder, Suite},
};
use burn::{
  module::Module,
  nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig},
  optim::GradientsParams,
  tensor::{
    activation::{gelu, log_softmax},
    DType, Device, Int, Tensor, TensorData,
  },
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use lob_data::Manifest;
use lob_data::{side, BookReplay, Episode};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{error::Error, fs, path::Path, time::Instant};

/// quantised book snapshot per event (see the tokenizer notes)
pub const CTX_DIM: usize = 43;
const LVL_DIM: usize = 2;
pub const N_COLS: usize = 8;
pub const COL_NAMES: [&str; N_COLS] = [
  "dt",
  "class",
  "cont",
  "level(add)",
  "level(rank)",
  "pos",
  "full",
  "qty",
];
/// which field's conditioning each column uses
const COL_FIELD: [usize; N_COLS] = [
  f::DT,
  f::CLASS,
  f::CONT,
  f::LEVEL,
  f::LEVEL,
  f::POS,
  f::FULL,
  f::QTY,
];
const LN2: f32 = std::f32::consts::LN_2;

// ------------------------------------------------------------------ cache

const EV_CACHE: &str = "events-v1.bin";
const EV_MAGIC: &[u8] = b"LOBE";
/// bump when `snapshot` or the tokenizer changes meaning
const EVENT_FEATURE_VERSION: u64 = 1;

fn ev_fingerprint(dir: &Path, m: &Manifest, q: &Quant) -> std::io::Result<Vec<u8>> {
  let mut fp = crate::cache::fingerprint(dir, m)?;
  let mut h = Fnv::new();
  h.bytes(format!("{q:?}").as_bytes());
  h.u64(EVENT_FEATURE_VERSION);
  h.u64(CTX_DIM as u64);
  h.u64(N_FIELDS as u64);
  fp.extend(h.hex().into_bytes());
  Ok(fp)
}

const EV_BYTES: usize = 2 * N_FIELDS + 8 + CTX_DIM;

fn ev_store(dir: &Path, fp: &[u8], e: &EpisodeEvents) -> std::io::Result<()> {
  let mut o = Vec::with_capacity(e.ev.len() * EV_BYTES + e.grid_end.len() * 4 + fp.len() + 64);
  o.extend_from_slice(EV_MAGIC);
  o.extend((fp.len() as u32).to_le_bytes());
  o.extend_from_slice(fp);
  for v in [
    e.first_scored as u64,
    e.ev.len() as u64,
    e.grid_end.len() as u64,
  ] {
    o.extend(v.to_le_bytes());
  }
  for s in &e.ev {
    for t in s.tok {
      o.extend(t.to_le_bytes());
    }
    o.extend(s.lvl_n.to_le_bytes());
    o.extend(s.lvl_qty.to_le_bytes());
    o.extend_from_slice(&s.ctx);
  }
  for g in &e.grid_end {
    o.extend(g.to_le_bytes());
  }
  let tmp = dir.join(format!("events.{}.tmp", std::process::id()));
  fs::write(&tmp, &o)?;
  fs::rename(tmp, dir.join(EV_CACHE))
}

struct Rd<'a> {
  b: &'a [u8],
  p: usize,
}

impl<'a> Rd<'a> {
  fn take(&mut self, n: usize) -> Option<&'a [u8]> {
    let s = self.b.get(self.p..self.p.checked_add(n)?)?;
    self.p += n;
    Some(s)
  }
  fn u64(&mut self) -> Option<u64> {
    Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
  }
}

/// None if there is no cache, it is stale (fingerprint differs) or damaged.
fn ev_load(dir: &Path, fp: &[u8]) -> Option<EpisodeEvents> {
  let bytes = fs::read(dir.join(EV_CACHE)).ok()?;
  let mut r = Rd { b: &bytes, p: 0 };
  if r.take(4)? != EV_MAGIC {
    return None;
  }
  let n = u32::from_le_bytes(r.take(4)?.try_into().ok()?) as usize;
  if r.take(n)? != fp {
    return None;
  }
  let first_scored = usize::try_from(r.u64()?).ok()?;
  let ne = usize::try_from(r.u64()?).ok()?;
  let ng = usize::try_from(r.u64()?).ok()?;
  let body = r.take(ne.checked_mul(EV_BYTES)?)?;
  let grid = r.take(ng.checked_mul(4)?)?;
  if r.p != bytes.len() || first_scored > ne {
    return None;
  }
  let ev = body
    .chunks_exact(EV_BYTES)
    .map(|c| {
      let mut tok = [0u16; N_FIELDS];
      for (i, t) in tok.iter_mut().enumerate() {
        *t = u16::from_le_bytes([c[2 * i], c[2 * i + 1]]);
      }
      let o = 2 * N_FIELDS;
      let mut ctx = [0u8; CTX_DIM];
      ctx.copy_from_slice(&c[o + 8..]);
      StoredEvent {
        tok,
        lvl_n: u32::from_le_bytes(c[o..o + 4].try_into().unwrap()),
        lvl_qty: u32::from_le_bytes(c[o + 4..o + 8].try_into().unwrap()),
        ctx,
      }
    })
    .collect();
  let grid_end = grid
    .chunks_exact(4)
    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
    .collect();
  Some(EpisodeEvents {
    ev,
    first_scored,
    grid_end,
  })
}

fn build_episode_cached(dir: &Path, name: &str, q: &Quant) -> Result<EpisodeEvents, String> {
  let m = lob_data::read_manifest(dir).map_err(|e| format!("{name}: {e}"))?;
  let fp = ev_fingerprint(dir, &m, q).map_err(|e| format!("{name}: {e}"))?;
  if let Some(hit) = ev_load(dir, &fp) {
    return Ok(hit);
  }
  let built = build_episode(dir, name, q)?;
  let _ = ev_store(dir, &fp, &built); // a failed cache write is not an error
  Ok(built)
}

/// Tokenised episodes, indexed by their position in the dataset (None = not asked for).
fn tokenise_ids(
  ds: &Dataset,
  ids: &[usize],
  q: &Quant,
) -> Result<Vec<Option<EpisodeEvents>>, String> {
  let mut ids = ids.to_vec();
  ids.sort_unstable();
  ids.dedup();
  let built: Result<Vec<(usize, EpisodeEvents)>, String> = ids
    .par_iter()
    .map(|&i| build_episode_cached(ds.dir(i), &ds.eps[i].name, q).map(|e| (i, e)))
    .collect();
  let mut out: Vec<Option<EpisodeEvents>> = (0..ds.eps.len()).map(|_| None).collect();
  for (i, e) in built? {
    out[i] = Some(e);
  }
  Ok(out)
}

/// Training episodes: long enough for a window, with something to score after the warm-up.
fn episodes_for(
  ds: &Dataset,
  ids: &[usize],
  q: &Quant,
  t: usize,
) -> Result<Vec<EpisodeEvents>, String> {
  Ok(
    tokenise_ids(ds, ids, q)?
      .into_iter()
      .flatten()
      .filter(|e| e.ev.len() > t && e.first_scored < e.ev.len())
      .collect(),
  )
}

pub(crate) fn lvl_features(n: u32, qty: u64) -> [f32; 2] {
  [(1.0 + n as f32).ln() / 3.0, (1.0 + qty as f32).ln() / 6.0]
}

// ------------------------------------------------------------------ probe bridge

pub struct EventEmbedder<'a> {
  net: &'a EventNet,
  eps: &'a [Option<EpisodeEvents>],
  t: usize,
  vocab: &'a Vocab,
  dev: &'a Device,
  d: usize,
}

impl<'a> EventEmbedder<'a> {
  /// `net` must be in inference mode (`.valid()`), on `dev`.
  pub fn new(
    net: &'a EventNet,
    eps: &'a [Option<EpisodeEvents>],
    cfg: &'a EventCfg,
    dev: &'a Device,
  ) -> Result<Self, String> {
    Ok(Self {
      net,
      eps,
      t: cfg.window,
      vocab: &cfg.vocab,
      dev,
      d: cfg.d_model,
    })
  }
}

impl Embedder for EventEmbedder<'_> {
  fn dim(&self) -> usize {
    2 * self.d
  }

  fn covers(&self, s: Sample) -> bool {
    self.eps[s.ep as usize]
      .as_ref()
      .is_some_and(|e| e.grid_end[s.t as usize] as usize >= self.t)
  }

  /// The T events up to the grid time of each sample: last state and mean state.
  fn embed(&self, _ds: &Dataset, samples: &[Sample]) -> Vec<f32> {
    let (t, d) = (self.t, self.d);
    let mut out = Vec::with_capacity(samples.len() * 2 * d);
    for chunk in samples.chunks(16) {
      let (mut tok, mut ctx) = (Vec::new(), Vec::new());
      for s in chunk {
        let e = self.eps[s.ep as usize]
          .as_ref()
          .expect("episode was not tokenised");
        let end = e.grid_end[s.t as usize] as usize;
        // clamping the window forward would show the model events from AFTER the sample
        assert!(
          end >= t,
          "sample at step {} has only {end} events before it",
          s.t
        );
        for ev in &e.ev[end - t..end] {
          let h = to_host(ev);
          tok.extend((0..N_FIELDS).map(|fl| self.vocab.input_index(&h.tok, fl)));
          ctx.extend_from_slice(&h.ctx);
        }
      }
      let b = chunk.len();
      let tok = Tensor::<3, Int>::from_data(TensorData::new(tok, [b, t, N_FIELDS]), self.dev);
      let s = self
        .net
        .enc
        .forward(tok, f32_tensor(ctx, [b, t, CTX_DIM], self.dev));
      let last = s.clone().narrow(1, t - 1, 1).reshape([b, d]);
      let mean = s.mean_dim(1).reshape([b, d]);
      out.extend(to_vec(Tensor::cat(vec![last, mean], 1)));
    }
    out
  }
}

/// The latent and direction probes for an event model (trained against an untrained one and the
/// raw-feature control), on the same grid samples as the other objectives.
#[allow(clippy::too_many_arguments)]
pub fn event_suite(
  ds: &Dataset,
  view: &EvalView,
  prep: &Prep,
  ecfg: &EventCfg,
  trained: &EventNet,
  holdout: &Option<String>,
  seed: u64,
  plain: &Device,
) -> Result<Suite, Box<dyn Error>> {
  let eps = tokenise_ids(ds, &view.ids, &Quant::standard())?;
  plain.seed(seed.wrapping_add(0x5EED));
  let random = EventNet::new(ecfg, plain).valid();
  let a = EventEmbedder::new(trained, &eps, ecfg, plain)?;
  let r = EventEmbedder::new(&random, &eps, ecfg, plain)?;
  let sets = eval_sets(prep, holdout);
  let sets_ref: Vec<(&str, &[Sample])> = sets.iter().map(|(n, s)| (n.as_str(), *s)).collect();
  Ok(probe::run_suite_with(
    &a,
    &r,
    ds,
    &view.split,
    &prep.norm,
    &prep.lab,
    &sets_ref,
  ))
}

pub fn train_event(
  ds: &mut Dataset,
  split: &Split,
  cfg: &TrainCfg,
  out: &Path,
) -> Result<(), Box<dyn Error>> {
  if cfg.gpus > 1 {
    return Err("--gpus above 1 is not supported for the event objective yet".into());
  }
  let t = cfg.event_window;
  let burn = (t / 8).clamp(1, 64);
  let quant = Quant::standard();
  let vocab = Vocab::from_quant(&quant);
  let ecfg = EventCfg {
    arch: cfg.arch.clone(),
    d_model: cfg.channels,
    window: t,
    vocab: vocab.clone(),
  };
  ecfg.validate()?; // before the (slow) tokenisation
  fs::create_dir_all(out)?;
  let rt = Runtime::new(cfg.gpus, cfg.precision, cfg.seed)?; // before any tensor exists

  let started = Instant::now();
  let (train, val, test) = {
    let d: &Dataset = ds;
    (
      episodes_for(d, &split.train, &quant, t)?,
      episodes_for(d, &split.val, &quant, t)?,
      episodes_for(d, &split.test, &quant, t)?,
    )
  };
  if train.is_empty() || val.is_empty() || test.is_empty() {
    return Err(format!(
      "a split has no episode with more than {t} events: lower --event-window or generate longer episodes"
    )
    .into());
  }
  let n_events: usize = train.iter().map(|e| e.ev.len()).sum();
  println!(
    "tokenised {} train / {} val / {} test episodes in {:.1}s; {n_events} training events",
    train.len(),
    val.len(),
    test.len(),
    started.elapsed().as_secs_f64()
  );

  let devices = &rt.train_devices;
  let mut net = EventNet::new(&ecfg, &devices[0]);
  println!(
    "event model {}: {} parameters, window {t} events, burn-in {burn}",
    cfg.arch.name,
    net.num_params()
  );
  let mut optim = adam(cfg).init();
  let mut rng = Rng::new(cfg.seed);

  let mut marg = Marginal::new(&vocab);
  let mut mrng = Rng::new(cfg.seed ^ 0xA11);
  for _ in 0..64 {
    let ws = sample_windows(&mut mrng, &train, cfg.batch, t, burn);
    marg.add(&host_batch(&train, &ws, t, &vocab));
  }
  let val_ws = eval_windows(&val, t, burn, 256);
  let test_ws = eval_windows(&test, t, burn, 256);

  let mut best: Option<(f64, EventNet)> = None;
  let (started, mut seen) = (Instant::now(), 0usize);
  for step in 1..=cfg.steps {
    let lr = lr_at(cfg, step);
    let ws = sample_windows(&mut rng, &train, cfg.batch, t, burn);
    seen += ws.len() * t;
    let h = host_batch(&train, &ws, t, &vocab);
    let loss = net.nll(&h.to_device(&devices[0])).loss();
    if step % 50 == 0 || step == 1 {
      let v = scalar(loss.clone());
      check_finite(v, cfg)?;
      println!(
        "step {step:>5}/{}  bits/event {v:.4}  lr {lr:.2e}  {:.0} events/s",
        cfg.steps,
        seen as f64 / started.elapsed().as_secs_f64()
      );
    }
    let scaled = if cfg.loss_scale == 1.0 {
      loss
    } else {
      loss.mul_scalar(cfg.loss_scale)
    };
    let grads = GradientsParams::from_grads(scaled.backward(), &net);
    if step == 1 && grads.is_empty() {
      return Err("no gradients reached the model parameters".into());
    }
    net = optim.step(lr, net, grads);

    if step % cfg.eval_every == 0 || step == cfg.steps {
      let r = evaluate(&net.valid(), &val, &val_ws, t, &vocab, &marg, &rt.plain);
      let bpe = r.bits_per_event();
      println!(
        "  val @ {step}: {bpe:.4} bits/event (marginal {:.4})",
        r.marg.iter().sum::<f64>() / r.events.max(1.0)
      );
      if best.as_ref().map_or(true, |(b, _)| bpe < *b) {
        best = Some((bpe, net.clone()));
      }
    }
  }

  let (best_val, best_net) =
    best.ok_or("no evaluation ran: raise --steps or lower --eval-every")?;
  let inference = best_net.valid();
  let val_r = evaluate(&inference, &val, &val_ws, t, &vocab, &marg, &rt.plain);
  let test_r = evaluate(&inference, &test, &test_ws, t, &vocab, &marg, &rt.plain);
  println!("\nvalidation (best checkpoint, {best_val:.4} bits/event):");
  val_r.print();
  println!("\ntest:");
  test_r.print();
  drop((train, val, test)); // the probes tokenise their own (cached) views

  // frozen-representation probes on the grid samples, same split and controls as the others
  let view = eval_view(ds, split, cfg.eval_episodes, false, cfg.seed)?;
  let prep = prepare(ds, split, &view.split, false, cfg.flat_frac)?;

  fs::write(out.join("event.json"), serde_json::to_vec_pretty(&ecfg)?)?;
  let net_cfg = NetCfg {
    features: N_FEATURES,
    channels: cfg.channels,
    embed: 2 * cfg.channels,
    arch: cfg.arch.clone(),
    window: ds.window,
    n_moves: 1,
  };
  best_net.save_into(&mut BurnpackStore::from_file(out.join("model.bpk")))?;
  let mut metrics = serde_json::json!({
    "objective": "event",
    "precision": cfg.precision.name(),
    "gpus": 1,
    "event_window": t,
    "validation_event": val_r.to_json(),
    "test_event": test_r.to_json(),
    "parameters": best_net.num_params(),
    "train_seconds": started.elapsed().as_secs_f64(),
  });
  // a grid-style NetCfg so run.json is readable by compare, ledger and probe
  save_run(out, cfg, ds, split, &view, &net_cfg, &prep, metrics.clone())?;

  let suite = event_suite(
    ds,
    &view,
    &prep,
    &ecfg,
    &inference,
    &cfg.holdout,
    cfg.seed,
    &rt.plain,
  )?;
  probe::print_suite(&suite);

  metrics["suite"] = serde_json::to_value(&suite)?;
  metrics["train_seconds"] = started.elapsed().as_secs_f64().into();
  save_run(out, cfg, ds, split, &view, &net_cfg, &prep, metrics)
}

// ------------------------------------------------------------------ vocabulary

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Vocab {
  /// input vocabulary per field, WITHOUT the NONE index (LEVEL = n_add + n_rank)
  pub size: [usize; N_FIELDS],
  pub n_add: usize,
  pub n_rank: usize,
}

impl Vocab {
  pub fn from_quant(q: &Quant) -> Self {
    let (n_add, n_rank) = (q.n_add_level(), q.rank.len());
    let mut size = [0; N_FIELDS];
    size[f::DT] = q.dt.len();
    size[f::CLASS] = N_CLASS;
    size[f::CONT] = 2;
    size[f::LEVEL] = n_add + n_rank;
    size[f::POS] = q.pos.len();
    size[f::FULL] = 2;
    size[f::QTY] = q.qty.len();
    Self {
      size,
      n_add,
      n_rank,
    }
  }

  /// number of classes of each output column
  pub fn out(&self) -> [usize; N_COLS] {
    [
      self.size[f::DT],
      N_CLASS,
      2,
      self.n_add,
      self.n_rank,
      self.size[f::POS],
      2,
      self.size[f::QTY],
    ]
  }

  /// Token as an input index: NONE gets its own slot, rank levels sit after the add levels.
  pub fn input_index(&self, tok: &[u16; N_FIELDS], field: usize) -> i64 {
    let t = tok[field];
    if t == NONE {
      return self.size[field] as i64;
    }
    if field == f::LEVEL && tok[f::CLASS] >= 2 {
      return (self.n_add + t as usize) as i64;
    }
    t as i64
  }

  /// (target index, weight) per loss column. Not-applicable columns get (0, 0).
  fn columns(&self, tok: &[u16; N_FIELDS]) -> ([i64; N_COLS], [f32; N_COLS]) {
    let get = |fl: usize| {
      if tok[fl] == NONE {
        (0i64, 0f32)
      } else {
        (tok[fl] as i64, 1f32)
      }
    };
    let add = tok[f::CLASS] < 2;
    let lv = get(f::LEVEL);
    let pairs = [
      get(f::DT),
      get(f::CLASS),
      get(f::CONT),
      if add { lv } else { (0, 0.0) },
      if add { (0, 0.0) } else { lv },
      get(f::POS),
      get(f::FULL),
      get(f::QTY),
    ];
    (pairs.map(|p| p.0), pairs.map(|p| p.1))
  }
}

// ------------------------------------------------------------------ host batches

#[derive(Clone, Copy)]
pub struct HostEvent {
  pub tok: [u16; N_FIELDS],
  /// orders and size at the level the event acts on, BEFORE it (from `tokens::Target`)
  pub lvl_n: u32,
  pub lvl_qty: u64,
  /// dequantised book snapshot AFTER the event
  pub ctx: [f32; CTX_DIM],
}

/// Windows of T+1 events, flattened on the host. Kept separate from the device tensors so the
/// marginal baseline and tests can read it, and so a device-side gather can replace it later.
pub struct HostBatch {
  pub b: usize,
  pub t: usize,
  /// [b, t+1, 7] input indices for events 0..=t
  pub tok: Vec<i64>,
  /// [b, t, CTX_DIM] for events 0..t-1
  pub ctx: Vec<f32>,
  /// [b, t, 2] level context of the target events 1..=t
  pub lvl: Vec<f32>,
  /// [b, t, N_COLS] targets and weights of events 1..=t (weights include the position mask)
  pub tgt: Vec<i64>,
  pub w: Vec<f32>,
  /// [b, t]: 1 where the target event is scored
  pub pos_w: Vec<f32>,
}

impl HostBatch {
  /// Each window has T+1 events; `first` is the index (1..=T) of its first SCORED target event:
  /// the burn-in and the warm-up are masked by raising it.
  pub fn from_windows(ws: &[(&[HostEvent], usize)], v: &Vocab) -> Self {
    let b = ws.len();
    let t = ws[0].0.len() - 1;
    let mut h = HostBatch {
      b,
      t,
      tok: Vec::with_capacity(b * (t + 1) * N_FIELDS),
      ctx: Vec::with_capacity(b * t * CTX_DIM),
      lvl: Vec::with_capacity(b * t * LVL_DIM),
      tgt: Vec::with_capacity(b * t * N_COLS),
      w: Vec::with_capacity(b * t * N_COLS),
      pos_w: Vec::with_capacity(b * t),
    };
    for &(ev, first) in ws {
      assert_eq!(ev.len(), t + 1, "windows must have equal length");
      for e in ev {
        h.tok
          .extend((0..N_FIELDS).map(|fl| v.input_index(&e.tok, fl)));
      }
      for e in &ev[..t] {
        h.ctx.extend_from_slice(&e.ctx);
      }
      for (k, e) in ev[1..].iter().enumerate() {
        let scored = (k + 1 >= first) as u8 as f32;
        let (cols, wts) = v.columns(&e.tok);
        h.tgt.extend(cols);
        h.w.extend(wts.map(|x| x * scored));
        h.pos_w.push(scored);
        h.lvl.push((1.0 + e.lvl_n as f32).ln() / 3.0);
        h.lvl.push((1.0 + e.lvl_qty as f32).ln() / 6.0);
      }
    }
    h
  }

  pub fn to_device(&self, dev: &Device) -> EventBatch {
    let (b, t) = (self.b, self.t);
    let ints = |v: &Vec<i64>, shape: [usize; 3]| {
      Tensor::<3, Int>::from_data(TensorData::new(v.clone(), shape), dev)
    };
    EventBatch {
      tok: ints(&self.tok, [b, t + 1, N_FIELDS]),
      ctx: f32_tensor(self.ctx.clone(), [b, t, CTX_DIM], dev),
      lvl: f32_tensor(self.lvl.clone(), [b, t, LVL_DIM], dev),
      tgt: ints(&self.tgt, [b, t, N_COLS]),
      w: f32_tensor(self.w.clone(), [b, t, N_COLS], dev),
      pos_w: f32_tensor(self.pos_w.clone(), [b, t], dev),
    }
  }
}

pub struct EventBatch {
  pub tok: Tensor<3, Int>,
  pub ctx: Tensor<3>,
  pub lvl: Tensor<3>,
  pub tgt: Tensor<3, Int>,
  pub w: Tensor<3>,
  pub pos_w: Tensor<2>,
}

// ------------------------------------------------------------------ encoder

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct EventCfg {
  pub arch: ArchSpec,
  pub d_model: usize,
  /// events per input window (T)
  pub window: usize,
  pub vocab: Vocab,
}

impl EventCfg {
  pub fn validate(&self) -> Result<(), String> {
    self.arch.validate_causal()?;
    self.arch.validate(self.d_model, self.window)
  }
}

fn build_blocks(spec: &ArchSpec, d: usize, dev: &Device) -> Vec<Block> {
  let mut blocks = Vec::new();
  for l in &spec.layers {
    for _ in 0..l.repeat() {
      blocks.push(match *l {
        LayerSpec::Mamba2 {
          heads,
          d_state,
          expand,
          d_conv,
          chunk,
          ..
        } => Block::Ssd(SsdBlock::new(
          d,
          SsdOpts::mamba2(heads, d_state, expand, d_conv, chunk),
          false,
          dev,
        )),
        LayerSpec::Mamba3 {
          heads,
          d_state,
          expand,
          rank,
          trapezoid,
          rope,
          conv,
          d_conv,
          chunk,
          ..
        } => Block::Ssd(SsdBlock::new(
          d,
          SsdOpts::mamba3(
            heads,
            d_state,
            expand,
            rank,
            trapezoid,
            rope,
            conv.then_some(d_conv),
            chunk,
          ),
          false,
          dev,
        )),
        LayerSpec::Swiglu { ff_mult, .. } => Block::Swiglu(SwigluBlock::new(d, ff_mult, dev)),
        _ => unreachable!("EventCfg::validate rejects non-causal layers"),
      });
    }
  }
  blocks
}

#[derive(Module, Debug)]
pub struct EventEncoder {
  emb: Vec<Embedding>,
  ctx: Linear,
  blocks: Vec<Block>,
  norm: LayerNorm,
}

impl EventEncoder {
  /// The config must have passed `EventCfg::validate`.
  pub fn new(cfg: &EventCfg, dev: &Device) -> Self {
    let d = cfg.d_model;
    Self {
      emb: cfg
        .vocab
        .size
        .iter()
        .map(|&n| EmbeddingConfig::new(n + 1, d).init(dev))
        .collect(),
      ctx: LinearConfig::new(CTX_DIM, d).init(dev),
      blocks: build_blocks(&cfg.arch, d, dev),
      norm: LayerNormConfig::new(d).init(dev),
    }
  }

  pub fn init_state(&self, b: usize, dev: &Device) -> Vec<BlockState> {
    self.blocks.iter().map(|k| k.init_state(b, dev)).collect()
  }

  /// tok [b, 1, 7], ctx [b, 1, CTX_DIM] -> [b, 1, d]
  pub fn step(&self, tok: Tensor<3, Int>, ctx: Tensor<3>, st: &mut [BlockState]) -> Tensor<3> {
    let [b, _, _] = tok.dims();
    let mut x = self.ctx.forward(ctx);
    for (fl, e) in self.emb.iter().enumerate() {
      x = x + e.forward(tok.clone().narrow(2, fl, 1).reshape([b, 1]));
    }
    for (blk, s) in self.blocks.iter().zip(st) {
      x = blk.step(x, s);
    }
    self.norm.forward(x)
  }

  /// tok [b, t, 7] (input indices of events 0..t-1), ctx [b, t, CTX_DIM] -> states [b, t, d].
  /// Causal: state k depends on events 0..=k only.
  pub fn forward(&self, tok: Tensor<3, Int>, ctx: Tensor<3>) -> Tensor<3> {
    let [b, t, _] = tok.dims();
    let mut x = self.ctx.forward(ctx);
    for (fl, e) in self.emb.iter().enumerate() {
      let ids = tok.clone().narrow(2, fl, 1).reshape([b, t]);
      x = x + e.forward(ids);
    }
    let mut s = x.swap_dims(1, 2); // blocks take [batch, channels, time]
    for blk in &self.blocks {
      s = blk.forward(s);
    }
    self.norm.forward(s.swap_dims(1, 2))
  }
}

// ------------------------------------------------------------------ heads

#[derive(Module, Debug)]
pub struct EventHeads {
  /// target-side embeddings of the fields DT..FULL (QTY is last, nothing follows it)
  cond_emb: Vec<Embedding>,
  lvl: Linear,
  norms: Vec<LayerNorm>,
  hid: Vec<Linear>,
  out: Vec<Linear>,
}

impl EventHeads {
  pub fn new(cfg: &EventCfg, dev: &Device) -> Self {
    let d = cfg.d_model;
    let outs = cfg.vocab.out();
    Self {
      cond_emb: (0..N_FIELDS - 1)
        .map(|fl| EmbeddingConfig::new(cfg.vocab.size[fl] + 1, d).init(dev))
        .collect(),
      lvl: LinearConfig::new(LVL_DIM, d).init(dev),
      norms: (0..N_COLS)
        .map(|_| LayerNormConfig::new(d).init(dev))
        .collect(),
      hid: (0..N_COLS)
        .map(|_| LinearConfig::new(d, d).init(dev))
        .collect(),
      out: outs
        .iter()
        .map(|&n| LinearConfig::new(d, n).init(dev))
        .collect(),
    }
  }

  /// Add what becomes known once field `fl - 1` is fixed, before predicting field `fl`.
  pub(crate) fn advance(
    &self,
    mut c: Tensor<3>,
    fl: usize,
    prev: Tensor<2, Int>,
    lvl: Option<Tensor<3>>,
  ) -> Tensor<3> {
    c = c + self.cond_emb[fl - 1].forward(prev);
    if let (true, Some(l)) = (fl == f::POS, lvl) {
      c = c + self.lvl.forward(l);
    }
    c
  }

  pub(crate) fn column(&self, col: usize, c: Tensor<3>) -> Tensor<3> {
    let x = self.norms[col].forward(c);
    self.out[col].forward(gelu(self.hid[col].forward(x)))
  }

  pub fn logits(&self, h: Tensor<3>, tok: Tensor<3, Int>, lvl: Tensor<3>) -> Vec<Tensor<3>> {
    let [b, t, _] = tok.dims();
    let mut conds = vec![h];
    for fl in 1..N_FIELDS {
      let prev = tok.clone().narrow(2, fl - 1, 1).reshape([b, t]);
      let next = self.advance(conds[fl - 1].clone(), fl, prev, Some(lvl.clone()));
      conds.push(next);
    }
    (0..N_COLS)
      .map(|col| self.column(col, conds[COL_FIELD[col]].clone()))
      .collect()
  }
}

// ------------------------------------------------------------------ net and loss

/// Summed bits per column, how many events each column applied to, and the scored events.
pub struct Nll {
  pub bits: Tensor<1>,   // [N_COLS]
  pub cnt: Tensor<1>,    // [N_COLS]
  pub events: Tensor<1>, // [1]
}

impl Nll {
  /// Training loss: bits per scored event, summed over fields.
  pub fn loss(&self) -> Tensor<1> {
    self.bits.clone().sum() / self.events.clone().add_scalar(1e-6)
  }
}

#[derive(Module, Debug)]
pub struct EventNet {
  pub enc: EventEncoder,
  pub heads: EventHeads,
}

impl EventNet {
  pub fn new(cfg: &EventCfg, dev: &Device) -> Self {
    Self {
      enc: EventEncoder::new(cfg, dev),
      heads: EventHeads::new(cfg, dev),
    }
  }

  pub fn nll(&self, b: &EventBatch) -> Nll {
    let [bs, t1, _] = b.tok.dims();
    let t = t1 - 1;
    let h = self
      .enc
      .forward(b.tok.clone().narrow(1, 0, t), b.ctx.clone());
    let logits = self
      .heads
      .logits(h, b.tok.clone().narrow(1, 1, t), b.lvl.clone());
    let (mut bits, mut cnt) = (Vec::new(), Vec::new());
    for (col, lg) in logits.into_iter().enumerate() {
      // accumulate in f32 even when the model computes in bf16 / f16
      let lp = log_softmax(lg, 2).cast(DType::F32);
      let idx = b.tgt.clone().narrow(2, col, 1); // [b, t, 1]
      let nll = lp.gather(2, idx).reshape([bs, t]).neg();
      let w = b
        .w
        .clone()
        .narrow(2, col, 1)
        .reshape([bs, t])
        .cast(DType::F32);
      bits.push((nll * w.clone()).sum().mul_scalar(1.0 / LN2));
      cnt.push(w.sum());
    }
    Nll {
      bits: Tensor::cat(bits, 0),
      cnt: Tensor::cat(cnt, 0),
      events: b.pos_w.clone().sum(),
    }
  }
}

// ------------------------------------------------------------------ evaluation

/// Marginal distribution of each column on the training windows: the model must beat it.
pub struct Marginal {
  counts: Vec<Vec<f64>>,
}

impl Marginal {
  pub fn new(v: &Vocab) -> Self {
    Self {
      counts: v.out().iter().map(|&n| vec![0.5; n]).collect(), // add-half smoothing
    }
  }

  pub fn add(&mut self, h: &HostBatch) {
    for (i, (&y, &w)) in h.tgt.iter().zip(&h.w).enumerate() {
      if w > 0.0 {
        self.counts[i % N_COLS][y as usize] += 1.0;
      }
    }
  }

  /// Bits this marginal would spend on a batch, per column.
  pub fn bits(&self, h: &HostBatch) -> [f64; N_COLS] {
    let tot: Vec<f64> = self.counts.iter().map(|c| c.iter().sum()).collect();
    let mut out = [0f64; N_COLS];
    for (i, (&y, &w)) in h.tgt.iter().zip(&h.w).enumerate() {
      if w > 0.0 {
        let c = i % N_COLS;
        out[c] -= (self.counts[c][y as usize] / tot[c]).log2();
      }
    }
    out
  }
}

#[derive(Default)]
pub struct Report {
  bits: [f64; N_COLS],
  marg: [f64; N_COLS],
  cnt: [f64; N_COLS],
  events: f64,
}

impl Report {
  pub fn add(&mut self, n: &Nll, h: &HostBatch, m: &Marginal) {
    let (bits, cnt, ev) = (
      to_vec(n.bits.clone()),
      to_vec(n.cnt.clone()),
      to_vec(n.events.clone()),
    );
    let mb = m.bits(h);
    for c in 0..N_COLS {
      self.bits[c] += bits[c] as f64;
      self.cnt[c] += cnt[c] as f64;
      self.marg[c] += mb[c];
    }
    self.events += ev[0] as f64;
  }

  pub fn bits_per_event(&self) -> f64 {
    self.bits.iter().sum::<f64>() / self.events.max(1.0)
  }

  pub fn to_json(&self) -> serde_json::Value {
    let e = self.events.max(1.0);
    let fields: Vec<serde_json::Value> = (0..N_COLS)
      .map(|c| {
        serde_json::json!({
          "field": COL_NAMES[c],
          "applies": self.cnt[c] / e,
          "bits": self.bits[c] / e,
          "marginal_bits": self.marg[c] / e,
        })
      })
      .collect();
    serde_json::json!({
      "events": self.events,
      "bits_per_event": self.bits_per_event(),
      "marginal_bits_per_event": self.marg.iter().sum::<f64>() / e,
      "fields": fields,
    })
  }

  pub fn print(&self) {
    let e = self.events.max(1.0);
    println!(
      "{:<12} {:>8} {:>10} {:>10} {:>9}   (bits per scored event)",
      "field", "applies", "model", "marginal", "gain"
    );
    for c in 0..N_COLS {
      let (m, g) = (self.bits[c] / e, self.marg[c] / e);
      println!(
        "{:<12} {:>7.0}% {m:>10.4} {g:>10.4} {:>9.4}",
        COL_NAMES[c],
        100.0 * self.cnt[c] / e,
        g - m
      );
    }
    let (m, g) = (
      self.bits.iter().sum::<f64>() / e,
      self.marg.iter().sum::<f64>() / e,
    );
    println!(
      "{:<12} {:>8} {m:>10.4} {g:>10.4} {:>9.4}",
      "total",
      "",
      g - m
    );
  }
}

// ------------------------------------------------------------------ episode data (in memory)

/// One event as stored: the context is quantised to bytes (about 70 B per event in all).
pub(crate) struct StoredEvent {
  tok: [u16; N_FIELDS],
  lvl_n: u32,
  lvl_qty: u32,
  ctx: [u8; CTX_DIM],
}

pub(crate) struct EpisodeEvents {
  ev: Vec<StoredEvent>,
  /// index of the first event at or after the end of the warm-up: earlier ones are context only
  first_scored: usize,
  grid_end: Vec<u32>,
}

fn q8(x: f64, scale: f64) -> u8 {
  (scale * x).round().clamp(0.0, 255.0) as u8
}

/// Book after an event, as bytes: per side 10 gaps between populated levels (the first is 0:
/// the spread has its own slot) and 10 log sizes, then the spread and the queue length at each
/// touch. Layout: bid gaps 0..10, bid sizes 10..20, ask gaps 20..30, ask sizes 30..40,
/// spread 40, bid queue 41, ask queue 42.
pub(crate) fn snapshot(rp: &BookReplay, book: &OrderTracker) -> [u8; CTX_DIM] {
  let mut c = [0u8; CTX_DIM];
  let mut touch: [Option<u32>; 2] = [None, None];
  for (s, base) in [(side::BID, 0usize), (side::ASK, 20usize)] {
    let levels = rp.depth(s, 10);
    let mut prev: Option<u32> = None;
    for (k, (p, l)) in levels.iter().enumerate() {
      if let Some(pp) = prev {
        c[base + k] = (*p as i64 - pp as i64).unsigned_abs().min(255) as u8;
      }
      c[base + 10 + k] = q8((l.qty as f64).ln_1p(), 16.0);
      prev = Some(*p);
    }
    touch[s as usize] = levels.first().map(|x| x.0);
  }
  if let (Some(b), Some(a)) = (touch[0], touch[1]) {
    c[40] = (a as i64 - b as i64).unsigned_abs().min(255) as u8;
  }
  for (s, i) in [(side::BID, 41usize), (side::ASK, 42usize)] {
    if let Some(p) = touch[s as usize] {
      c[i] = q8((book.at(s, p).map_or(0, |l| l.n) as f64).ln_1p(), 8.0);
    }
  }
  c
}

fn build_episode(dir: &Path, name: &str, q: &Quant) -> Result<EpisodeEvents, String> {
  let ep = Episode::load(dir).map_err(|e| format!("{name}: {e}"))?;
  let mut tk = Tokenizer::new(q.clone(), ep.manifest.start_mid);
  let mut rp = BookReplay::new();
  let warm = ep.warmup_us();
  let mut ev = Vec::with_capacity(ep.events.len());
  let mut first_scored = None;
  for (i, r) in ep.events.iter().enumerate() {
    let tg = tk.push(r).map_err(|e| format!("{name}, event {i}: {e}"))?;
    rp.apply(r);
    if first_scored.is_none() && r.t_us >= warm {
      first_scored = Some(i);
    }
    ev.push(StoredEvent {
      tok: tg.tok,
      lvl_n: tg.lvl_n,
      lvl_qty: tg.lvl_qty.min(u32::MAX as u64) as u32,
      ctx: snapshot(&rp, tk.book()),
    });
  }
  let first_scored = first_scored.unwrap_or(ev.len());
  let period = ep.manifest.latent_period_us.max(1);
  let steps = (ep.manifest.latent_rows as usize).min(ep.latents.len() / ep.cols());
  let (mut grid_end, mut k) = (Vec::with_capacity(steps), 0usize);
  for i in 0..steps {
    let t = i as u64 * period;
    while k < ep.events.len() && ep.events[k].t_us <= t {
      k += 1;
    }
    grid_end.push(k as u32);
  }
  Ok(EpisodeEvents {
    ev,
    first_scored,
    grid_end,
  })
}

fn to_host(s: &StoredEvent) -> HostEvent {
  let mut ctx = [0f32; CTX_DIM];
  for (o, c) in ctx.iter_mut().zip(&s.ctx) {
    *o = *c as f32 / 32.0;
  }
  HostEvent {
    tok: s.tok,
    lvl_n: s.lvl_n,
    lvl_qty: s.lvl_qty as u64,
    ctx,
  }
}

/// A window of T+1 events starting at event `o` of episode `ep`; targets from index `first`.
#[derive(Clone, Copy)]
struct Win {
  ep: usize,
  o: usize,
  first: usize,
}

fn win_for(e: &EpisodeEvents, ep: usize, o: usize, burn: usize) -> Win {
  // score from the first post-warm-up event, and never inside the burn-in of the window
  Win {
    ep,
    o,
    first: e.first_scored.saturating_sub(o).max(burn).max(1),
  }
}

fn host_batch(eps: &[EpisodeEvents], ws: &[Win], t: usize, v: &Vocab) -> HostBatch {
  let evs: Vec<Vec<HostEvent>> = ws
    .iter()
    .map(|w| eps[w.ep].ev[w.o..w.o + t + 1].iter().map(to_host).collect())
    .collect();
  let refs: Vec<(&[HostEvent], usize)> =
    evs.iter().zip(ws).map(|(e, w)| (&e[..], w.first)).collect();
  HostBatch::from_windows(&refs, v)
}

/// Random training windows. Offsets are chosen so that at least one event after the warm-up is
/// scored (`first <= t`): episodes are filtered for this when loaded.
fn sample_windows(
  rng: &mut Rng,
  eps: &[EpisodeEvents],
  b: usize,
  t: usize,
  burn: usize,
) -> Vec<Win> {
  (0..b)
    .map(|_| {
      let ep = rng.below(eps.len());
      let e = &eps[ep];
      let lo = e.first_scored.saturating_sub(t);
      let hi = e.ev.len() - t - 1;
      win_for(e, ep, lo + rng.below(hi - lo + 1), burn)
    })
    .collect()
}

/// Windows that tile each episode (scored ranges do not overlap), thinned evenly to `max`.
fn eval_windows(eps: &[EpisodeEvents], t: usize, burn: usize, max: usize) -> Vec<Win> {
  let mut all = Vec::new();
  for (ep, e) in eps.iter().enumerate() {
    let mut o = e.first_scored.saturating_sub(t);
    while o + t + 1 <= e.ev.len() {
      all.push(win_for(e, ep, o, burn));
      o += t + 1 - burn;
    }
  }
  if max == 0 || all.len() <= max {
    return all;
  }
  let step = all.len() as f64 / max as f64;
  (0..max).map(|i| all[(i as f64 * step) as usize]).collect()
}

fn evaluate(
  net: &EventNet,
  eps: &[EpisodeEvents],
  ws: &[Win],
  t: usize,
  v: &Vocab,
  m: &Marginal,
  dev: &Device,
) -> Report {
  let mut r = Report::default();
  for chunk in ws.chunks(16) {
    let h = host_batch(eps, chunk, t, v);
    let n = net.nll(&h.to_device(dev));
    r.add(&n, &h, m);
  }
  r
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::arch::preset;

  fn cfg(window: usize) -> EventCfg {
    EventCfg {
      arch: preset("mamba3").unwrap(),
      d_model: 32,
      window,
      vocab: Vocab::from_quant(&Quant::standard()),
    }
  }

  /// A deterministic event stream with valid token ranges and a mix of classes.
  fn events(n: usize, salt: usize, v: &Vocab) -> Vec<HostEvent> {
    (0..n)
      .map(|i| {
        let r = |m: usize, k: usize| ((i * 31 + k * 17 + salt * 7) % m) as u16;
        let class = r(N_CLASS, 1);
        let add = class < 2;
        let mut tok = [NONE; N_FIELDS];
        tok[f::DT] = r(v.size[f::DT], 2);
        tok[f::CLASS] = class;
        tok[f::LEVEL] = if add { r(v.n_add, 3) } else { r(v.n_rank, 3) };
        if class != 2 && class != 3 {
          tok[f::CONT] = r(2, 4);
        }
        if !add {
          tok[f::POS] = r(v.size[f::POS], 5);
          tok[f::FULL] = r(2, 6);
        }
        if add || tok[f::FULL] == 0 {
          tok[f::QTY] = r(v.size[f::QTY], 7);
        }
        let mut ctx = [0f32; CTX_DIM];
        for (j, c) in ctx.iter_mut().enumerate() {
          *c = (((i * 13 + j * 5 + salt) % 17) as f32) / 17.0 - 0.5;
        }
        HostEvent {
          tok,
          lvl_n: (i % 5) as u32,
          lvl_qty: (i * 3 % 40) as u64,
          ctx,
        }
      })
      .collect()
  }

  fn batch(
    t: usize,
    salt: usize,
    first: usize,
    v: &Vocab,
    dev: &Device,
  ) -> (HostBatch, EventBatch) {
    let ev: Vec<Vec<HostEvent>> = (0..3).map(|b| events(t + 1, salt + b, v)).collect();
    let ws: Vec<(&[HostEvent], usize)> = ev.iter().map(|e| (&e[..], first)).collect();
    let h = HostBatch::from_windows(&ws, v);
    let d = h.to_device(dev);
    (h, d)
  }

  fn max_diff(a: Tensor<3>, b: Tensor<3>) -> f32 {
    to_vec(a)
      .iter()
      .zip(to_vec(b))
      .map(|(x, y)| (x - y).abs())
      .fold(0.0, f32::max)
  }

  #[test]
  fn the_encoder_is_causal() {
    let dev = Device::default();
    let c = cfg(16);
    c.validate().unwrap();
    let enc = EventEncoder::new(&c, &dev);
    let (_, a) = batch(16, 1, 1, &c.vocab, &dev);
    let (_, b) = batch(16, 1, 1, &c.vocab, &dev);
    // rewrite every event after position 9 in `b`: tokens (all fields) and context
    let cut = 9usize;
    let t = 16usize;
    let tok_b = Tensor::cat(
      vec![
        b.tok.clone().narrow(1, 0, cut + 1),
        b.tok.clone().narrow(1, cut + 1, t - cut) * 0 + 1,
      ],
      1,
    );
    let ctx_b = Tensor::cat(
      vec![
        b.ctx.clone().narrow(1, 0, cut + 1),
        b.ctx.clone().narrow(1, cut + 1, t - cut - 1) * 0.0 + 3.0,
      ],
      1,
    );
    let sa = enc.forward(a.tok.clone().narrow(1, 0, t), a.ctx.clone());
    let sb = enc.forward(tok_b.narrow(1, 0, t), ctx_b);
    let before = max_diff(
      sa.clone().narrow(1, 0, cut + 1),
      sb.clone().narrow(1, 0, cut + 1),
    );
    let after = max_diff(
      sa.narrow(1, cut + 1, t - cut - 1),
      sb.narrow(1, cut + 1, t - cut - 1),
    );
    assert!(before < 1e-4, "an earlier state moved: {before}");
    assert!(
      after > 1e-4,
      "later states did not react: the test changed nothing"
    );
  }

  #[test]
  fn heads_do_not_see_what_comes_after_their_field() {
    let dev = Device::default();
    let c = cfg(8);
    let heads = EventHeads::new(&c, &dev);
    let (_, bt) = batch(8, 2, 1, &c.vocab, &dev);
    let h = Tensor::<3>::ones([3, 8, 32], &dev).mul_scalar(0.3);
    let next = bt.tok.clone().narrow(1, 1, 8);
    let base = heads.logits(h.clone(), next.clone(), bt.lvl.clone());

    // zero out LEVEL..QTY of the target events and the level context
    let keep = next.clone().narrow(2, 0, f::LEVEL);
    let rest = next.narrow(2, f::LEVEL, N_FIELDS - f::LEVEL) * 0;
    let changed = heads.logits(h, Tensor::cat(vec![keep, rest], 2), bt.lvl.clone() * 0.0);
    // DT, CLASS, CONT and both LEVEL heads may only depend on DT..CONT
    for col in 0..=4 {
      let d = max_diff(base[col].clone(), changed[col].clone());
      assert!(d < 1e-5, "column {} saw a later field: {d}", COL_NAMES[col]);
    }
    // ... and the pos/full/qty heads do use them
    assert!(max_diff(base[5].clone(), changed[5].clone()) > 1e-6);
  }

  #[test]
  fn nll_counts_what_applies_and_is_finite() {
    let dev = Device::default();
    let c = cfg(12);
    let net = EventNet::new(&c, &dev);
    let (h, b) = batch(12, 3, 4, &c.vocab, &dev); // positions 1..3 are burn-in
    let n = net.nll(&b);
    let (bits, cnt, ev) = (
      to_vec(n.bits.clone()),
      to_vec(n.cnt.clone()),
      to_vec(n.events.clone()),
    );
    assert!(bits.iter().all(|x| x.is_finite() && *x >= 0.0));
    let scored: f32 = h.pos_w.iter().sum();
    assert_eq!(ev[0], scored);
    assert_eq!(scored as usize, 3 * (12 - 3)); // events 4..=12 in each of 3 windows
    assert_eq!(cnt[f::DT], scored); // every event has a DT
    assert!(cnt[3] + cnt[4] == scored); // each event uses exactly one LEVEL head
                                        // at initialisation each head is near uniform: bits/event near sum of log2(classes) it applies to
    let uni: f64 = (0..N_COLS)
      .map(|k| (c.vocab.out()[k] as f64).log2() * cnt[k] as f64)
      .sum::<f64>()
      / scored as f64;
    let got = to_vec(n.loss())[0] as f64;
    assert!(
      (got - uni).abs() < 0.35 * uni,
      "initial {got:.2} bits vs uniform {uni:.2}"
    );
  }

  #[test]
  fn arch_validation_rejects_non_causal_layers() {
    let mut c = cfg(8);
    c.arch = preset("bimamba3").unwrap();
    assert!(c.validate().is_err());
    c.arch = preset("transformer").unwrap();
    assert!(c.validate().is_err());
  }

  #[test]
  fn windows_score_only_after_warmup_and_burn_in() {
    let mk = |n: usize, fs: usize| EpisodeEvents {
      ev: (0..n)
        .map(|_| StoredEvent {
          tok: [NONE; N_FIELDS],
          lvl_n: 0,
          lvl_qty: 0,
          ctx: [0; CTX_DIM],
        })
        .collect(),
      first_scored: fs,
      grid_end: vec![],
    };
    let e = mk(100, 40);
    assert_eq!(win_for(&e, 0, 0, 4).first, 40); // warm-up ends inside the window
    assert_eq!(win_for(&e, 0, 30, 4).first, 10);
    assert_eq!(win_for(&e, 0, 60, 4).first, 4); // all after the warm-up: only the burn-in
                                                // eval windows tile: scored ranges o+first..=o+t do not overlap
    let ws = eval_windows(&[e], 16, 4, 0);
    for w in ws.windows(2) {
      assert_eq!(w[1].o + w[1].first, w[0].o + 16 + 1);
    }
  }

  #[test]
  fn the_event_cache_round_trips_and_rejects_other_fingerprints() {
    let dir = std::env::temp_dir().join(format!("lob-ml-evcache-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let ev: Vec<StoredEvent> = (0..5u32)
      .map(|i| StoredEvent {
        tok: [i as u16, 1, 2, 3, NONE, 5, 6],
        lvl_n: i,
        lvl_qty: 10 * i,
        ctx: [i as u8; CTX_DIM],
      })
      .collect();
    let e = EpisodeEvents {
      ev,
      first_scored: 2,
      grid_end: vec![0, 2, 5],
    };
    ev_store(&dir, b"fp-a", &e).unwrap();
    let back = ev_load(&dir, b"fp-a").unwrap();
    assert_eq!(
      (back.first_scored, back.grid_end.clone()),
      (2, vec![0, 2, 5])
    );
    assert_eq!(back.ev[3].tok, e.ev[3].tok);
    assert_eq!(
      (back.ev[4].lvl_n, back.ev[4].lvl_qty, back.ev[4].ctx[7]),
      (4, 40, 4)
    );
    assert!(ev_load(&dir, b"fp-b").is_none()); // regenerated episode or changed quantiser
    let p = dir.join(EV_CACHE);
    let good = fs::read(&p).unwrap();
    fs::write(&p, &good[..good.len() - 1]).unwrap();
    assert!(ev_load(&dir, b"fp-a").is_none()); // truncated
    let _ = fs::remove_dir_all(dir);
  }
}
