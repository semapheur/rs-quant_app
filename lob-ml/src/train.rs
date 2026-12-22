//! Shared setup, the supervised baseline, and re-evaluation of saved runs.
//! A plain training loop (Burn 0.22 custom-loop pattern, no `Learner`), so each step is
//! visible and easy to swap for another objective; see `masked.rs` for self-supervision.
//! Device handling, streaming and multi-GPU live in `engine.rs`; precision in `precision.rs`.
//!
//! Supervised targets: direction over the primary horizon (3 classes) plus one Huber
//! regression head per horizon (primary + `--aux-horizons`), weighted 1.0, 0.5, 0.3, ...
//! Evaluation reports rank IC per horizon with a bootstrap over episodes (`ic.rs`).
//! `--init-from` starts the encoder from a masked-pretraining run; `--freeze-steps` trains
//! only the heads for the first N steps.

use crate::dataset::{thin, Dataset, LabelSpec, Norm, Sample, Split};
use crate::edge::{self, Edge};
use crate::engine::{parallel_loss, Feed, Runtime, StreamCfg};
use crate::features::{IMBALANCE_IDX, N_FEATURES, SPREAD_IDX};
use crate::gpu::{DeviceData, EVAL_BATCH};
use crate::ic::{self, Ic};
use crate::model::{f32_tensor, scalar, to_vec, Encoder, MaskedNet, Net, NetCfg};
use crate::precision::Precision;
use crate::{cache, meta, orders};
use crate::{probe, rng::Rng};
use burn::{
  module::Module,
  nn::loss::CrossEntropyLoss,
  optim::{grad_clipping::GradientClippingConfig, AdamWConfig, GradientsParams},
  tensor::{Device, Int, Tensor, TensorData},
};
use burn_store::{ApplyResult, BurnpackStore, ModuleSnapshot};
use lob_proto::{stats, ModelKind};
use serde::{Deserialize, Serialize};
use std::{
  error::Error,
  f64::consts::PI,
  fs,
  path::{Path, PathBuf},
  time::Instant,
};

pub struct TrainCfg {
  pub objective: String, // "supervised" or "masked"
  pub holdout: Option<String>,
  pub steps: usize,
  /// samples per step across ALL devices
  pub batch: usize,
  pub lr: f64,
  pub channels: usize,
  pub embed: usize,
  pub arch: crate::arch::ArchSpec,
  pub flat_frac: f64,
  pub reg_weight: f64,
  pub mask_ratio: f64,
  pub mask_span: usize,
  pub seed: u64,
  pub eval_every: usize,
  pub include_flagged: bool,
  pub precision: Precision,
  /// multiplies the loss before the backward pass
  pub loss_scale: f32,
  pub gpus: usize,
  /// 0 = keep every training episode resident; otherwise stream pools of this many episodes
  pub pool_episodes: usize,
  pub pool_steps: usize,
  /// 0 = evaluate on every split episode; otherwise at most this many per part
  pub eval_episodes: usize,
  /// Huber threshold, in units of the target's standard deviation
  pub huber_delta: f64,
  /// start the encoder from this masked-pretraining run directory
  pub init_from: Option<PathBuf>,
  /// with --init-from: steps during which only the heads are trained
  pub freeze_steps: usize,
  /// gradient-norm clip (0 = off)
  pub clip: f32,
  pub weight_decay: f32,
  pub cost_ticks: f64,
  pub event_window: usize,
  pub ema: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Hyper {
  pub steps: usize,
  pub batch: usize,
  pub lr: f64,
  pub reg_weight: f64,
  pub huber_delta: f64,
  pub mask_ratio: f64,
  pub mask_span: usize,
  pub ema: f64,
  pub clip: f32,
  pub weight_decay: f32,
  pub loss_scale: f32,
  pub pool_episodes: usize,
  pub pool_steps: usize,
  pub eval_every: usize,
  pub event_window: usize,
}

/// Everything needed to rebuild a run: the network, the split and the normalisation.
#[derive(Serialize, Deserialize)]
pub struct RunInfo {
  pub objective: String,
  pub holdout: Option<String>,
  pub net: NetCfg,
  pub window: usize,
  pub horizon: usize,
  #[serde(default)]
  pub aux_horizons: Vec<usize>,
  pub flat_frac: f64,
  pub include_flagged: bool,
  pub norm: Norm,
  pub labels: LabelSpec,
  pub train: Vec<String>,
  pub val: Vec<String>,
  pub test: Vec<String>,
  #[serde(default)]
  pub precision: Precision,
  #[serde(default)]
  pub seed: u64,
  /// effective per-part cap used for evaluation (0 = none)
  #[serde(default)]
  pub eval_episodes: usize,
  /// provenance (absent in runs saved before it existed)
  #[serde(default)]
  pub meta: meta::RunMeta,
  #[serde(default)]
  pub hyper: Option<Hyper>,
}

/// Samples, normalisation and label thresholds, all fitted on the training episodes only.
pub struct Prep {
  pub val: Vec<Sample>,
  pub test: Vec<Sample>,
  pub norm: Norm,
  pub lab: LabelSpec,
  /// std of the raw move at each horizon (primary first), to scale the regression targets
  pub move_std: Vec<f64>,
}

/// The episodes evaluation runs on: the whole split, or a bounded random subset of each part
/// (always bounded when streaming, so evaluation memory does not grow with the dataset).
pub struct EvalView {
  pub split: Split,
  pub ids: Vec<usize>,
  pub max: usize,
}

pub fn eval_view(
  ds: &mut Dataset,
  split: &Split,
  eval_episodes: usize,
  streaming: bool,
  seed: u64,
) -> Result<EvalView, Box<dyn Error>> {
  let max = if eval_episodes > 0 {
    eval_episodes
  } else if streaming {
    32
  } else {
    0
  };
  let view = if max > 0 {
    split.bounded(max, seed)
  } else {
    split.clone()
  };
  let ids = view.all();
  ds.load_feats(&ids)?;
  Ok(EvalView {
    split: view,
    ids,
    max,
  })
}

pub fn prepare(
  ds: &Dataset,
  split: &Split,
  view: &Split,
  streaming: bool,
  flat_frac: f64,
) -> Result<Prep, Box<dyn Error>> {
  let label_eps: Vec<usize> = if streaming {
    let t = &split.train;
    let step = (t.len() as f64 / 128.0).max(1.0);
    (0..t.len().min(128))
      .map(|i| t[(i as f64 * step) as usize])
      .collect()
  } else {
    split.train.clone()
  };
  let train = ds.samples(&label_eps, 1);
  let val = thin(ds.samples(&view.val, 2), 20_000);
  let test = thin(ds.samples(&view.test, 2), 40_000);
  if train.is_empty() || val.is_empty() || test.is_empty() {
    return Err("a split has no valid samples: generate more or longer episodes".into());
  }
  let norm = ds.fit_norm(&split.train);
  let fit = thin(train.clone(), 100_000);
  let lab = ds.fit_labels(&fit, flat_frac);
  let move_std = ds.fit_move_std(&fit);
  println!(
    "samples: {} {}, val {}, test {}; flat band +-{:.2} ticks over {} steps; horizons {:?}",
    if streaming { "label-fit" } else { "train" },
    train.len(),
    val.len(),
    test.len(),
    lab.theta,
    ds.horizon,
    ds.horizons()
  );
  Ok(Prep {
    val,
    test,
    norm,
    lab,
    move_std,
  })
}

pub fn names(ds: &Dataset, ids: &[usize]) -> Vec<String> {
  ids.iter().map(|&i| ds.eps[i].name.clone()).collect()
}

/// AdamW with decoupled weight decay, gradient-norm clipping and (in f16) a safe epsilon.
/// The clip threshold is scaled with the loss, since the gradients are.
pub fn adam(cfg: &TrainCfg) -> AdamWConfig {
  let mut c = AdamWConfig::new().with_weight_decay(cfg.weight_decay);
  if cfg.clip > 0.0 {
    c = c.with_grad_clipping(Some(GradientClippingConfig::Norm(
      cfg.clip * cfg.loss_scale,
    )));
  }
  // in f16 the default epsilon (1e-8) underflows to zero, which turns zero-gradient updates into NaN
  if cfg.precision == Precision::F16 {
    c = c.with_epsilon(1e-4);
  }
  c
}

/// Linear warmup (5% of the steps, at most 300), then cosine decay to 5% of the peak.
pub fn lr_at(cfg: &TrainCfg, step: usize) -> f64 {
  let warm = (cfg.steps / 20).clamp(1, 300);
  if step <= warm {
    return cfg.lr * step as f64 / warm as f64;
  }
  let p = (step - warm) as f64 / (cfg.steps - warm).max(1) as f64;
  cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + (PI * p).cos()))
}

/// Write run.json and metrics.json.
#[allow(clippy::too_many_arguments)]
pub fn save_run(
  out: &Path,
  cfg: &TrainCfg,
  ds: &Dataset,
  split: &Split,
  view: &EvalView,
  net: &NetCfg,
  prep: &Prep,
  metrics: serde_json::Value,
) -> Result<(), Box<dyn Error>> {
  let data_id = ds
    .data_id(&split.all())
    .unwrap_or_else(|e| format!("unavailable: {e}"));
  let info = RunInfo {
    objective: cfg.objective.clone(),
    holdout: cfg.holdout.clone(),
    net: net.clone(),
    window: ds.window,
    horizon: ds.horizon,
    aux_horizons: ds.aux_horizons.clone(),
    flat_frac: cfg.flat_frac,
    include_flagged: cfg.include_flagged,
    norm: prep.norm.clone(),
    labels: prep.lab,
    train: names(ds, &split.train),
    val: names(ds, &split.val),
    test: names(ds, &split.test),
    precision: cfg.precision,
    seed: cfg.seed,
    eval_episodes: view.max,
    meta: meta::RunMeta::collect(data_id, split.all().len()),
    hyper: Some(Hyper {
      steps: cfg.steps,
      batch: cfg.batch,
      lr: cfg.lr,
      reg_weight: cfg.reg_weight,
      huber_delta: cfg.huber_delta,
      mask_ratio: cfg.mask_ratio,
      mask_span: cfg.mask_span,
      ema: cfg.ema,
      clip: cfg.clip,
      weight_decay: cfg.weight_decay,
      loss_scale: cfg.loss_scale,
      pool_episodes: cfg.pool_episodes,
      pool_steps: cfg.pool_steps,
      eval_every: cfg.eval_every,
      event_window: cfg.event_window,
    }),
  };
  fs::write(out.join("run.json"), serde_json::to_vec_pretty(&info)?)?;
  fs::write(
    out.join("metrics.json"),
    serde_json::to_vec_pretty(&metrics)?,
  )?;
  println!(
    "\nsaved model.bpk, run.json and metrics.json to {}",
    out.display()
  );
  Ok(())
}

/// Per-step evaluation sets for the direction probe: validation (always in-distribution)
/// and test (held-out simulator model when `--holdout` is used).
pub fn eval_sets<'a>(prep: &'a Prep, holdout: &Option<String>) -> Vec<(String, &'a [Sample])> {
  let test_name = match holdout {
    Some(h) => format!("test (held-out {h})"),
    None => "test".to_string(),
  };
  vec![
    ("validation".to_string(), &prep.val[..]),
    (test_name, &prep.test[..]),
  ]
}

pub fn random_encoder(net: &NetCfg, plain: &Device, seed: u64) -> Encoder {
  plain.seed(seed.wrapping_add(0x5EED));
  Encoder::new(net, plain).valid()
}

pub fn stream_cfg(cfg: &TrainCfg) -> Option<StreamCfg> {
  (cfg.pool_episodes > 0).then_some(StreamCfg {
    pool_episodes: cfg.pool_episodes,
    pool_steps: cfg.pool_steps,
  })
}

/// A non-finite loss means training has diverged (or, in f16, overflowed): stop with advice.
pub fn check_finite(v: f32, cfg: &TrainCfg) -> Result<(), Box<dyn Error>> {
  if v.is_finite() {
    return Ok(());
  }
  Err(format!(
    "the loss became {v} ({} precision, loss scale {}). Lower --lr, use --precision bf16 or f32, or lower --loss-scale",
    cfg.precision.name(),
    cfg.loss_scale
  )
  .into())
}

/// Fail unless the file filled every tensor of the module and every stored tensor found a home.
/// A silent partial load would leave random weights in a "trained" encoder.
pub fn check_applied(what: &str, r: &ApplyResult) -> Result<(), Box<dyn Error>> {
  let some = |v: Vec<String>| v.into_iter().take(5).collect::<Vec<_>>().join(", ");
  if !r.is_success() || !r.missing.is_empty() || !r.unused.is_empty() {
    return Err(
      format!(
        "{what} does not match this architecture: {} errors{}, {} tensors missing from the file [{}], {} in the file but unused [{}]",
        r.errors.len(),
        r.errors.first().map_or(String::new(), |e| format!(" (first: {e:?})")),
        r.missing.len(),
        some(r.missing.iter().map(|(p, _)| p.clone()).collect()),
        r.unused.len(),
        some(r.unused.clone()),
      )
      .into(),
    );
  }
  Ok(())
}

// ---------------------------------------------------------------------------
// supervised baseline
// ---------------------------------------------------------------------------

/// Rank IC of the move heads for one simulator model.
#[derive(Serialize, Clone, Debug, Default)]
pub struct KindIc {
  pub kind: String,
  pub n: usize,
  pub ic: Vec<Ic>,
}

#[derive(Serialize, Clone, Debug, Default)]
pub struct Eval {
  pub n: usize,
  pub accuracy: f64,
  /// accuracy of always predicting the most common class in this set
  pub majority_accuracy: f64,
  /// accuracy of "up if the top-5 book imbalance is positive, down if negative"
  pub imbalance_rule_accuracy: f64,
  /// Pearson correlation of the primary move estimate with the true move
  pub move_corr: f64,
  /// horizons (steps) of the move heads, primary first
  pub horizons: Vec<usize>,
  /// Spearman IC per horizon, with a bootstrap interval over episodes
  pub ic: Vec<Ic>,
  /// the same per simulator model (only those with enough samples)
  pub ic_by_kind: Vec<KindIc>,
  /// confusion[true][predicted]: 0 = down, 1 = flat, 2 = up
  pub confusion: [[u64; 3]; 3],
  /// mean bid-ask spread over the samples, in ticks; a market-order round trip costs about one
  pub mean_spread_ticks: f64,
  /// gross tick edge of each move head (decile long/short, see edge.rs), one per horizon
  pub edge: Vec<Edge>,
}

fn int_tensor(data: Vec<i64>, device: &Device) -> Tensor<1, Int> {
  let n = data.len();
  Tensor::from_data(TensorData::new(data, [n]), device)
}

/// Huber loss of a residual: quadratic inside `delta`, linear outside.
fn huber<const D: usize>(r: Tensor<D>, delta: f32) -> Tensor<D> {
  let a = r.abs();
  let q = a.clone().clamp_max(delta);
  q.clone().square().mul_scalar(0.5) + (a - q).mul_scalar(delta)
}

/// Loss weight of the i-th horizon: 1.0, 0.5, 0.3, 0.2, 0.1, ...
fn horizon_weight(i: usize) -> f32 {
  [1.0, 0.5, 0.3, 0.2, 0.1][i.min(4)]
}

/// `reps` = bootstrap replicates for the IC intervals (0 = point estimates only, for the
/// periodic evaluations during training).
pub fn evaluate(
  model: &Net,
  ds: &Dataset,
  data: &DeviceData,
  samples: &[Sample],
  lab: &LabelSpec,
  device: &Device,
  reps: usize,
) -> Eval {
  let hs = ds.horizons();
  let n_h = hs.len();
  let mut conf = [[0u64; 3]; 3];
  let mut imb_hits = 0usize;
  let mut spread_sum = 0f64;
  let mut pred: Vec<Vec<f64>> = vec![Vec::with_capacity(samples.len()); n_h];
  let mut truth: Vec<Vec<f64>> = vec![Vec::with_capacity(samples.len()); n_h];
  for chunk in samples.chunks(EVAL_BATCH) {
    let (logits, mv) = model.forward(data.x(chunk, device));
    let (lg, mvv) = (to_vec(logits), to_vec(mv));
    assert_eq!(
      mvv.len(),
      chunk.len() * n_h,
      "model has {} move heads, dataset {n_h} horizons",
      mvv.len() / chunk.len()
    );
    for (i, s) in chunk.iter().enumerate() {
      let y = lab.class(ds.delta(*s));
      let row = &lg[i * 3..i * 3 + 3];
      let p = (0..3).max_by(|a, c| row[*a].total_cmp(&row[*c])).unwrap();
      conf[y][p] += 1;
      let base = s.t as usize * N_FEATURES;
      let feats = &ds.eps[s.ep as usize].feats;
      let imb = feats[base + IMBALANCE_IDX];
      spread_sum += feats[base + SPREAD_IDX] as f64 * 10.0; // the feature is spread / 10
      let ip = if imb > 0.0 {
        2
      } else if imb < 0.0 {
        0
      } else {
        1
      };
      imb_hits += (ip == y) as usize;
      for (h, &hz) in hs.iter().enumerate() {
        pred[h].push(mvv[i * n_h + h] as f64);
        truth[h].push(ds.delta_at(*s, hz));
      }
    }
  }
  let n = samples.len().max(1);
  let hits: u64 = (0..3).map(|c| conf[c][c]).sum();
  let majority = (0..3)
    .map(|c| conf[c].iter().sum::<u64>())
    .max()
    .unwrap_or(0);

  let eps: Vec<u32> = samples.iter().map(|s| s.ep).collect();
  let ic: Vec<Ic> = (0..n_h)
    .map(|h| ic::rank_ic(&pred[h], &truth[h], &eps, reps, 7 + h as u64))
    .collect();
  let edge: Vec<Edge> = (0..n_h)
    .map(|h| edge::decile_edge(&pred[h], &truth[h], &eps, reps, 27 + h as u64))
    .collect();
  let mut ic_by_kind = Vec::new();
  for kind in ModelKind::ALL {
    let idx: Vec<usize> = (0..samples.len())
      .filter(|&i| ds.eps[samples[i].ep as usize].kind == kind)
      .collect();
    if idx.len() < 200 {
      continue;
    }
    let sub_eps: Vec<u32> = idx.iter().map(|&i| eps[i]).collect();
    let per_h = (0..n_h)
      .map(|h| {
        let p: Vec<f64> = idx.iter().map(|&i| pred[h][i]).collect();
        let t: Vec<f64> = idx.iter().map(|&i| truth[h][i]).collect();
        ic::rank_ic(&p, &t, &sub_eps, reps, 17 + h as u64)
      })
      .collect();
    ic_by_kind.push(KindIc {
      kind: kind.info().name.to_string(),
      n: idx.len(),
      ic: per_h,
    });
  }

  Eval {
    n: samples.len(),
    accuracy: hits as f64 / n as f64,
    majority_accuracy: majority as f64 / n as f64,
    imbalance_rule_accuracy: imb_hits as f64 / n as f64,
    move_corr: stats::corr(&pred[0], &truth[0]).unwrap_or(0.0),
    horizons: hs,
    ic,
    ic_by_kind,
    confusion: conf,
    mean_spread_ticks: spread_sum / n as f64,
    edge,
  }
}

fn fmt_ic(hs: &[usize], ics: &[Ic]) -> String {
  hs.iter()
    .zip(ics)
    .map(|(h, i)| {
      if i.lo == i.hi {
        format!("IC@{h} {:+.3}", i.ic)
      } else {
        format!("IC@{h} {:+.3} [{:+.3}, {:+.3}]", i.ic, i.lo, i.hi)
      }
    })
    .collect::<Vec<_>>()
    .join("  ")
}

/// Below this many episodes an interval over episodes says little.
const MIN_EPISODES: usize = 20;

fn print_edge(e: &Eval, cost: f64, table: bool) {
  println!(
    "    gross tick edge (long top decile, short bottom, mid to mid; mean spread {:.2} ticks):",
    e.mean_spread_ticks
  );
  for (h, x) in e.horizons.iter().zip(&e.edge) {
    if x.n == 0 {
      println!("    edge@{h}: not computed (too few samples or tied predictions)");
      continue;
    }
    let net = if cost > 0.0 {
      format!(
        ", net of {cost:.3}: {:+.3} (lower bound {:+.3})",
        x.edge - cost,
        x.lo - cost
      )
    } else {
      String::new()
    };
    println!(
      "    edge@{h} {:+.3} [{:+.3}, {:+.3}] ticks/trade{net}; positive in {}/{} episodes; monotonic {:+.2}",
      x.edge, x.lo, x.hi, x.episodes_positive, x.episodes, x.monotonic
    );
    if table {
      let m: Vec<String> = x.decile_mean.iter().map(|v| format!("{v:+.2}")).collect();
      println!("      decile means (ticks, lowest first): {}", m.join(" "));
    }
  }
}

fn print_eval(tag: &str, e: &Eval, detail: bool, cost: f64) {
  println!(
    "{tag}: accuracy {:.3} (majority {:.3}, imbalance rule {:.3}), move corr {:.3}, n {}",
    e.accuracy, e.majority_accuracy, e.imbalance_rule_accuracy, e.move_corr, e.n
  );
  println!("    {}", fmt_ic(&e.horizons, &e.ic));
  if detail {
    if let Some(i) = e.ic.first() {
      println!(
        "    (95% interval from a bootstrap over {} episodes)",
        i.episodes
      );
      if i.episodes < MIN_EPISODES {
        println!(
          "    warning: only {} episodes; intervals over so few episodes are unreliable (aim for {MIN_EPISODES}+)",
          i.episodes
        );
      }
    }
    print_edge(e, cost, true);
    for k in &e.ic_by_kind {
      println!(
        "    {:<16} n {:>6}  {}",
        k.kind,
        k.n,
        fmt_ic(&e.horizons, &k.ic)
      );
    }
  }
}

/// Start the encoder from a masked-pretraining run. Refuses a run that saw this run's test
/// episodes (even without labels, that would leak the test inputs into the representation).
fn load_pretrained(
  model: &mut Net,
  dir: &Path,
  net: &NetCfg,
  ds: &Dataset,
  split: &Split,
  device: &Device,
) -> Result<(), Box<dyn Error>> {
  let info: RunInfo = serde_json::from_slice(&fs::read(dir.join("run.json"))?)?;
  let shape = |n: &NetCfg| serde_json::to_string(&(n.features, n.channels, n.embed, &n.arch));
  if shape(&info.net)? != shape(net)? || info.window != ds.window {
    return Err("the pretrained run has a different architecture, width or --window".into());
  }
  let seen: std::collections::HashSet<&String> = info.train.iter().chain(&info.val).collect();
  if names(ds, &split.test).iter().any(|n| seen.contains(n)) {
    return Err("the pretrained encoder was trained on episodes that are in this run's test set; use the same --seed/--holdout/data as the pretraining run".into());
  }
  if info.train != names(ds, &split.train) {
    println!("warning: this run's training episodes differ from the pretraining run's");
  }
  let enc = match info.objective.as_str() {
    "masked" | "jepa" => {
      let path = dir.join("model.bpk");
      let r = if info.objective == "masked" {
        let mut src = MaskedNet::new(net, device);
        let r = src.load_from(&mut BurnpackStore::from_file(&path))?;
        check_applied(&path.display().to_string(), &r)?;
        src.enc
      } else {
        let mut src = crate::jepa::JepaNet::new(net, device);
        let r = src.load_from(&mut BurnpackStore::from_file(&path))?;
        check_applied(&path.display().to_string(), &r)?;
        src.enc
      };
      r
    }
    o => {
      return Err(
        format!(
          "--init-from needs a masked or jepa run, {} is {o}",
          dir.display()
        )
        .into(),
      )
    }
  };
  model.enc = enc;
  println!("encoder initialised from {}", dir.display());
  Ok(())
}

pub fn train(
  ds: &mut Dataset,
  split: &Split,
  cfg: &TrainCfg,
  out: &Path,
) -> Result<(), Box<dyn Error>> {
  fs::create_dir_all(out)?;
  let rt = Runtime::new(cfg.gpus, cfg.precision, cfg.seed)?; // before any tensor exists
  let stream = stream_cfg(cfg);
  let view = eval_view(ds, split, cfg.eval_episodes, stream.is_some(), cfg.seed)?;
  let prep = prepare(ds, split, &view.split, stream.is_some(), cfg.flat_frac)?;
  let hs = ds.horizons();
  let n_h = hs.len();
  let net_cfg = NetCfg {
    features: N_FEATURES,
    channels: cfg.channels,
    embed: cfg.embed,
    arch: cfg.arch.clone(),
    window: ds.window,
    n_moves: n_h,
  };
  let devices = &rt.train_devices;
  if cfg.batch < devices.len() {
    return Err(
      format!(
        "--batch {} is smaller than the {} devices",
        cfg.batch,
        devices.len()
      )
      .into(),
    );
  }

  let mut model = Net::new(&net_cfg, &devices[0]);
  println!(
    "architecture {}: {} parameters",
    cfg.arch.name,
    model.num_params()
  );
  if let Some(dir) = &cfg.init_from {
    load_pretrained(&mut model, dir, &net_cfg, ds, split, &devices[0])?;
  }
  let mut optim = adam(cfg).init();
  let ces: Vec<CrossEntropyLoss> = devices
    .iter()
    .map(|d| CrossEntropyLoss::new(None, d))
    .collect();
  let mut rng = Rng::new(cfg.seed);
  let mut best: Option<(f64, Net)> = None;
  let weights: Vec<f32> = (0..n_h).map(horizon_weight).collect();

  let mut feed = Feed::new(
    ds,
    split.train.clone(),
    &view.ids,
    &prep.norm,
    devices,
    stream,
    &mut rng,
  )?;
  let data_eval = DeviceData::upload(ds, &prep.norm, &rt.plain, &view.ids);
  println!(
    "{} on {} device(s), precision {}; {}",
    cfg.objective,
    devices.len(),
    cfg.precision.name(),
    feed.describe()
  );
  let (started, mut seen) = (Instant::now(), 0usize);

  for step in 1..=cfg.steps {
    let lr = lr_at(cfg, step);
    let shards = feed.shards(ds, cfg.batch, &mut rng)?;
    seen += shards.iter().map(|s| s.len()).sum::<usize>();
    let dsr: &Dataset = ds;
    let loss = parallel_loss(&model, devices, &shards, |i, m, shard| {
      let dev = &devices[i];
      let b = shard.len();
      let y = int_tensor(
        shard
          .iter()
          .map(|s| prep.lab.class(dsr.delta(*s)) as i64)
          .collect(),
        dev,
      );
      // one scaled regression target per horizon: [b, n_h]
      let target = f32_tensor(
        shard
          .iter()
          .flat_map(|s| {
            hs.iter()
              .enumerate()
              .map(|(k, &hz)| (dsr.delta_at(*s, hz) / prep.move_std[k]).clamp(-20.0, 20.0) as f32)
              .collect::<Vec<_>>()
          })
          .collect(),
        [b, n_h],
        dev,
      );
      let w = f32_tensor(weights.clone(), [1, n_h], dev);
      let (logits, pred) = m.forward(feed.x(i, shard));
      let reg = (huber(pred - target, cfg.huber_delta as f32) * w).mean();
      ces[i].forward(logits, y) + reg.mul_scalar(cfg.reg_weight as f32)
    });
    if step % 50 == 0 || step == 1 {
      // reading the loss synchronises with the devices, so this rate is trustworthy
      let v = scalar(loss.clone());
      check_finite(v, cfg)?;
      println!(
        "step {step:>5}/{}  loss {v:.4}  lr {lr:.2e}  {:.0} samples/s{}",
        cfg.steps,
        seen as f64 / started.elapsed().as_secs_f64(),
        if step <= cfg.freeze_steps {
          "  (encoder frozen)"
        } else {
          ""
        }
      );
    }
    let scaled = if cfg.loss_scale == 1.0 {
      loss
    } else {
      loss.mul_scalar(cfg.loss_scale)
    };
    let mut raw = scaled.backward();
    // frozen phase: take only the heads' gradients, so the optimiser leaves the encoder alone
    let grads = if step <= cfg.freeze_steps {
      GradientsParams::from_module(&mut raw, &model.heads)
    } else {
      GradientsParams::from_grads(raw, &model)
    };
    if step == 1 {
      if grads.is_empty() {
        return Err("no gradients reached the model parameters".into());
      }
      println!(
        "gradients reached {} parameter tensors (this count must not change with --gpus)",
        grads.len()
      );
    }
    model = optim.step(lr, model, grads);

    if step % cfg.eval_every == 0 || step == cfg.steps {
      let v = evaluate(
        &model.valid(),
        ds,
        &data_eval,
        &prep.val,
        &prep.lab,
        &rt.plain,
        0,
      );
      print_eval(&format!("  val @ {step}"), &v, false, cfg.cost_ticks);
      if best.as_ref().map_or(true, |(a, _)| v.accuracy > *a) {
        best = Some((v.accuracy, model.clone()));
      }
    }
  }

  let (best_val, best_model) =
    best.ok_or("no evaluation ran: raise --steps or lower --eval-every")?;
  let inference = best_model.valid();
  println!("\nbest validation accuracy {best_val:.3}");
  let val = evaluate(
    &inference, ds, &data_eval, &prep.val, &prep.lab, &rt.plain, 500,
  );
  let test = evaluate(
    &inference, ds, &data_eval, &prep.test, &prep.lab, &rt.plain, 500,
  );
  print_eval("validation", &val, true, cfg.cost_ticks);
  print_eval(
    if cfg.holdout.is_some() {
      "test (held-out model)"
    } else {
      "test"
    },
    &test,
    true,
    cfg.cost_ticks,
  );

  best_model.save_into(&mut BurnpackStore::from_file(out.join("model.bpk")))?;
  let mut metrics = serde_json::json!({
    "objective": "supervised",
    "precision": cfg.precision.name(),
    "gpus": devices.len(),
    "init_from": cfg.init_from.as_ref().map(|p| p.display().to_string()),
    "freeze_steps": cfg.freeze_steps,
    "horizons": ds.horizons(),
    "validation": val,
    "test": test,
    "cost_ticks": cfg.cost_ticks,
    "parameters": model.num_params(),
    "train_seconds": started.elapsed().as_secs_f64(),
  });
  save_run(out, cfg, ds, split, &view, &net_cfg, &prep, metrics.clone())?;
  let random = random_encoder(&net_cfg, &rt.plain, cfg.seed);
  let sets = eval_sets(&prep, &cfg.holdout);
  let sets_ref: Vec<(&str, &[Sample])> = sets.iter().map(|(n, s)| (n.as_str(), *s)).collect();
  let suite = probe::run_suite(
    &inference.enc,
    &random,
    ds,
    &data_eval,
    &view.split,
    &prep.norm,
    &prep.lab,
    net_cfg.pooled_width(),
    &rt.plain,
    &sets_ref,
  );
  probe::print_suite(&suite);

  metrics["suite"] = serde_json::to_value(&suite)?;
  metrics["train_seconds"] = started.elapsed().as_secs_f64().into();
  save_run(out, cfg, ds, split, &view, &net_cfg, &prep, metrics)
}

// ---------------------------------------------------------------------------
// re-evaluating a saved run
// ---------------------------------------------------------------------------

/// Re-run the frozen-representation evaluation on a saved run (either objective).
pub fn probe_saved(run_dir: &Path, data_dir: &Path) -> Result<(), Box<dyn Error>> {
  let info: RunInfo = serde_json::from_slice(&fs::read(run_dir.join("run.json"))?)?;

  // everything that can be checked without the data goes first, so a stale run fails fast
  if info.net.features != N_FEATURES
    || info.norm.mean.len() != N_FEATURES
    || info.norm.std.len() != N_FEATURES
  {
    return Err(
      format!(
        "this run used {} features but this build has {N_FEATURES}; it cannot be probed",
        info.net.features
      )
      .into(),
    );
  }
  let mut net = info.net.clone();
  if net.window == 0 {
    net.window = info.window; // runs saved before the window was part of the config
  }
  net.arch.validate(net.width(), net.window)?;

  let rt = Runtime::new(1, info.precision, info.seed)?; // the saved weights are in this dtype
  let light = info.eval_episodes > 0;
  let mut ds = Dataset::load(
    data_dir,
    info.window,
    info.horizon,
    info.include_flagged,
    None,
    true,
    light,
  )?;
  ds.set_aux_horizons(info.aux_horizons.clone());

  // every episode the run used must be present: a silently smaller split would make the
  // numbers incomparable to the training run
  let index: std::collections::HashMap<String, usize> = ds
    .eps
    .iter()
    .enumerate()
    .map(|(i, e)| (e.name.clone(), i))
    .collect();
  let ids = |names: &[String]| -> Result<Vec<usize>, String> {
    names
      .iter()
      .map(|n| {
        index.get(n).copied().ok_or_else(|| {
          format!(
            "episode {n} from the run is not in {} (removed, flagged unhealthy, or a different data set?)",
            data_dir.display()
          )
        })
      })
      .collect()
  };
  let split = Split {
    train: ids(&info.train)?,
    val: ids(&info.val)?,
    test: ids(&info.test)?,
  };

  if info.meta.feature_version != 0 && info.meta.feature_version != cache::FEATURE_VERSION {
    eprintln!(
      "warning: this run used feature version {} but this build computes version {}: the features differ, so the probe is not comparable to the run",
      info.meta.feature_version,
      cache::FEATURE_VERSION
    );
  }
  if info.meta.feature_version != 0
    && info.meta.trade_resting_in_aux != orders::TRADE_RESTING_IN_AUX
  {
    eprintln!("warning: TRADE_RESTING_IN_AUX in orders.rs changed since this run, so its order-level features differ");
  }
  if !info.meta.data_id.is_empty() {
    match ds.data_id(&split.all()) {
      Ok(id) if id != info.meta.data_id => eprintln!(
        "warning: the data in {} is not what the run used (data id {} now, {} then)",
        data_dir.display(),
        id,
        info.meta.data_id
      ),
      Err(e) => eprintln!("warning: could not check the data id: {e}"),
      Ok(_) => {}
    }
  }

  // the same bounded subset as the training run's evaluation (same seed, same cap)
  let view_split = if info.eval_episodes > 0 {
    split.bounded(info.eval_episodes, info.seed)
  } else {
    split.clone()
  };
  let view_ids = view_split.all();
  ds.load_feats(&view_ids)?;
  let prep = Prep {
    val: thin(ds.samples(&view_split.val, 2), 20_000),
    test: thin(ds.samples(&view_split.test, 2), 40_000),
    norm: info.norm.clone(), // includes any ablation, saved as mean 0 / std 1e30
    lab: info.labels,
    move_std: Vec::new(), // only the training loss needs it
  };
  if info.objective == "event" {
    let ecfg: crate::event_net::EventCfg =
      serde_json::from_slice(&fs::read(run_dir.join("event.json"))?)?;
    let path = run_dir.join("model.bpk");
    let mut m = crate::event_net::EventNet::new(&ecfg, &rt.plain);
    let r = m.load_from(&mut BurnpackStore::from_file(&path))?;
    check_applied(&path.display().to_string(), &r)?;
    let view = EvalView {
      split: view_split.clone(),
      ids: view_ids.clone(),
      max: info.eval_episodes,
    };
    let suite = crate::event_net::event_suite(
      &ds,
      &view,
      &prep,
      &ecfg,
      &m.valid(),
      &info.holdout,
      info.seed,
      &rt.plain,
    )?;
    println!("run: event objective, {}", info.precision.name());
    probe::print_suite(&suite);
    return Ok(());
  }
  if prep.val.is_empty() || prep.test.is_empty() {
    return Err("a split has no valid samples in this data: was it regenerated?".into());
  }
  let data = DeviceData::upload(&ds, &info.norm, &rt.plain, &view_ids);

  let store_path = run_dir.join("model.bpk");
  let label = store_path.display().to_string();
  let encoder: Encoder = match info.objective.as_str() {
    "masked" => {
      let mut m = MaskedNet::new(&net, &rt.plain);
      let r = m.load_from(&mut BurnpackStore::from_file(&store_path))?;
      check_applied(&label, &r)?;
      m.enc
    }
    "jepa" => {
      let mut m = crate::jepa::JepaNet::new(&net, &rt.plain);
      let r = m.load_from(&mut BurnpackStore::from_file(&store_path))?;
      check_applied(&label, &r)?;
      m.enc
    }
    _ => {
      let mut m = Net::new(&net, &rt.plain);
      let r = m.load_from(&mut BurnpackStore::from_file(&store_path))?;
      check_applied(&label, &r)?;
      m.enc
    }
  };
  // the same seed as training used for its control, so the numbers reproduce
  let random = random_encoder(&net, &rt.plain, info.seed);
  let sets = eval_sets(&prep, &info.holdout);
  let sets_ref: Vec<(&str, &[Sample])> = sets.iter().map(|(n, s)| (n.as_str(), *s)).collect();
  let suite = probe::run_suite(
    &encoder,
    &random,
    &ds,
    &data,
    &view_split,
    &prep.norm,
    &prep.lab,
    net.pooled_width(),
    &rt.plain,
    &sets_ref,
  );
  println!(
    "run: {} objective, {}{}",
    info.objective,
    info.precision.name(),
    info
      .holdout
      .as_ref()
      .map_or(String::new(), |h| format!(", {h} held out"))
  );
  probe::print_suite(&suite);
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::arch::preset;

  fn cfg(channels: usize, arch: &str) -> NetCfg {
    NetCfg {
      features: N_FEATURES,
      channels,
      embed: 8,
      arch: preset(arch).unwrap(),
      window: 12,
      n_moves: 1,
    }
  }

  /// Load a saved model into a network of the same shape (must be accepted) and of other
  /// shapes (must be refused). `--nocapture` shows whether burn itself errors or returns
  /// an ApplyResult that only `check_applied` rejects.
  #[test]
  fn a_mismatched_checkpoint_is_refused_not_silently_ignored() {
    let dev = Device::default();
    let path = std::env::temp_dir().join(format!("lob-ml-load-{}.bpk", std::process::id()));
    let _ = fs::remove_file(&path);
    Net::new(&cfg(16, "cnn"), &dev)
      .save_into(&mut BurnpackStore::from_file(&path))
      .unwrap();

    let mut same = Net::new(&cfg(16, "cnn"), &dev);
    let r = same
      .load_from(&mut BurnpackStore::from_file(&path))
      .unwrap();
    check_applied("same shape", &r).unwrap();

    for (channels, arch) in [(24, "cnn"), (16, "mamba")] {
      let mut other = Net::new(&cfg(channels, arch), &dev);
      let outcome = match other.load_from(&mut BurnpackStore::from_file(&path)) {
        Err(e) => {
          eprintln!("{channels}/{arch}: burn itself refused: {e:?}");
          Err(())
        }
        Ok(r) => match check_applied("other shape", &r) {
          Err(e) => {
            eprintln!("{channels}/{arch}: load_from returned Ok, check_applied refused: {e}");
            Err(())
          }
          Ok(()) => Ok(()),
        },
      };
      assert!(
        outcome.is_err(),
        "{channels}/{arch} was accepted: random weights would pass silently"
      );
    }
    let _ = fs::remove_file(&path);
  }

  #[test]
  fn different_layers_with_the_same_stem_are_refused() {
    let dev = Device::default();
    let path = std::env::temp_dir().join(format!("lob-ml-load2-{}.bpk", std::process::id()));
    let _ = fs::remove_file(&path);
    Net::new(&cfg(16, "mamba"), &dev)
      .save_into(&mut BurnpackStore::from_file(&path))
      .unwrap();
    let mut other = Net::new(&cfg(16, "transformer"), &dev); // same stem width and kernel
    let refused = match other.load_from(&mut BurnpackStore::from_file(&path)) {
      Err(e) => {
        eprintln!("burn itself refused: {e:?}");
        true
      }
      Ok(r) => {
        let e = check_applied("other layers", &r);
        eprintln!("load_from returned Ok; check_applied: {e:?}");
        e.is_err()
      }
    };
    assert!(refused, "a checkpoint with different layers was accepted");
    let _ = fs::remove_file(&path);
  }
}
