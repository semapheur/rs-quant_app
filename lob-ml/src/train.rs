//! Shared setup, the supervised baseline, and re-evaluation of saved runs.
//! A plain training loop (Burn 0.22 custom-loop pattern, no `Learner`), so each step is
//! visible and easy to swap for another objective; see `masked.rs` for self-supervision.
//! Device handling, streaming and multi-GPU live in `engine.rs`; precision in `precision.rs`.

use crate::arch::ArchSpec;
use crate::dataset::{thin, Dataset, LabelSpec, Norm, Sample, Split};
use crate::engine::{parallel_loss, Feed, Runtime, StreamCfg};
use crate::features::{IMBALANCE_IDX, N_FEATURES};
use crate::gpu::{DeviceData, EVAL_BATCH};
use crate::model::{f32_tensor, scalar, to_vec, Encoder, MaskedNet, Net, NetCfg};
use crate::precision::Precision;
use crate::{probe, rng::Rng};
use burn::{
  module::Module,
  nn::loss::CrossEntropyLoss,
  optim::{AdamConfig, GradientsParams},
  tensor::{Device, Int, Tensor, TensorData},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use lob_proto::stats;
use serde::{Deserialize, Serialize};
use std::{error::Error, f64::consts::PI, fs, path::Path, time::Instant};

pub struct TrainCfg {
  pub objective: String, // "supervised" or "masked"
  pub holdout: Option<String>,
  pub steps: usize,
  /// samples per step across ALL devices
  pub batch: usize,
  pub lr: f64,
  pub channels: usize,
  pub embed: usize,
  pub arch: ArchSpec,
  pub flat_frac: f64,
  pub reg_weight: f64,
  pub mask_ratio: f64,
  pub mask_span: usize,
  pub seed: u64,
  pub eval_every: usize,
  pub include_flagged: bool,
  pub precision: Precision,
  /// multiplies the loss before the backward pass (Adam is insensitive to gradient scale)
  pub loss_scale: f32,
  pub gpus: usize,
  /// 0 = keep every training episode resident; otherwise stream pools of this many episodes
  pub pool_episodes: usize,
  pub pool_steps: usize,
  /// 0 = evaluate on every split episode; otherwise at most this many per part
  pub eval_episodes: usize,
}

/// Everything needed to rebuild a run: the network, the split and the normalisation.
#[derive(Serialize, Deserialize)]
pub struct RunInfo {
  pub objective: String,
  pub holdout: Option<String>,
  pub net: NetCfg,
  pub window: usize,
  pub horizon: usize,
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
}

/// Samples, normalisation and label thresholds, all fitted on the training episodes only.
pub struct Prep {
  pub val: Vec<Sample>,
  pub test: Vec<Sample>,
  pub norm: Norm,
  pub lab: LabelSpec,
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
    split.train.iter().copied().take(128).collect()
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
  let lab = ds.fit_labels(&thin(train.clone(), 100_000), flat_frac);
  println!(
    "samples: {} {}, val {}, test {}; flat band +-{:.2} ticks over {} steps",
    if streaming { "label-fit" } else { "train" },
    train.len(),
    val.len(),
    test.len(),
    lab.theta,
    ds.horizon
  );
  Ok(Prep {
    val,
    test,
    norm,
    lab,
  })
}

pub fn names(ds: &Dataset, ids: &[usize]) -> Vec<String> {
  ids.iter().map(|&i| ds.eps[i].name.clone()).collect()
}

pub fn adam(p: Precision) -> AdamConfig {
  let c = AdamConfig::new();
  // in f16 the default epsilon (1e-8) underflows to zero, which turns zero-gradient updates into NaN
  if p == Precision::F16 {
    c.with_epsilon(1e-4)
  } else {
    c
  }
}

pub fn lr_at(cfg: &TrainCfg, step: usize) -> f64 {
  cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + (PI * step as f64 / cfg.steps as f64).cos()))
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
  let info = RunInfo {
    objective: cfg.objective.clone(),
    holdout: cfg.holdout.clone(),
    net: net.clone(),
    window: ds.window,
    horizon: ds.horizon,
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

// ---------------------------------------------------------------------------
// supervised baseline
// ---------------------------------------------------------------------------

#[derive(Serialize, Clone, Debug, Default)]
pub struct Eval {
  pub n: usize,
  pub accuracy: f64,
  /// accuracy of always predicting the most common class in this set
  pub majority_accuracy: f64,
  /// accuracy of "up if the top-5 book imbalance is positive, down if negative"
  pub imbalance_rule_accuracy: f64,
  /// correlation of the move estimate with the true (scaled) move
  pub move_corr: f64,
  /// confusion[true][predicted]: 0 = down, 1 = flat, 2 = up
  pub confusion: [[u64; 3]; 3],
}

fn int_tensor(data: Vec<i64>, device: &Device) -> Tensor<1, Int> {
  let n = data.len();
  Tensor::from_data(TensorData::new(data, [n]), device)
}

pub fn evaluate(
  model: &Net,
  ds: &Dataset,
  data: &DeviceData,
  samples: &[Sample],
  lab: &LabelSpec,
  device: &Device,
) -> Eval {
  let mut conf = [[0u64; 3]; 3];
  let (mut imb_hits, mut pred_mv, mut true_mv) = (0usize, Vec::new(), Vec::new());
  for chunk in samples.chunks(EVAL_BATCH) {
    let (logits, mv) = model.forward(data.x(chunk, device));
    let (lg, mvv) = (to_vec(logits), to_vec(mv));
    for (i, s) in chunk.iter().enumerate() {
      let delta = ds.delta(*s);
      let y = lab.class(delta);
      let row = &lg[i * 3..i * 3 + 3];
      let p = (0..3).max_by(|a, c| row[*a].total_cmp(&row[*c])).unwrap();
      conf[y][p] += 1;
      let imb = ds.eps[s.ep as usize].feats[s.t as usize * N_FEATURES + IMBALANCE_IDX];
      let ip = if imb > 0.0 {
        2
      } else if imb < 0.0 {
        0
      } else {
        1
      };
      imb_hits += (ip == y) as usize;
      pred_mv.push(mvv[i] as f64);
      true_mv.push(delta / lab.delta_std);
    }
  }
  let n = samples.len().max(1);
  let hits: u64 = (0..3).map(|c| conf[c][c]).sum();
  let majority = (0..3)
    .map(|c| conf[c].iter().sum::<u64>())
    .max()
    .unwrap_or(0);
  Eval {
    n: samples.len(),
    accuracy: hits as f64 / n as f64,
    majority_accuracy: majority as f64 / n as f64,
    imbalance_rule_accuracy: imb_hits as f64 / n as f64,
    move_corr: stats::corr(&pred_mv, &true_mv).unwrap_or(0.0),
    confusion: conf,
  }
}

fn print_eval(tag: &str, e: &Eval) {
  println!(
    "{tag}: accuracy {:.3} (majority {:.3}, imbalance rule {:.3}), move corr {:.3}, n {}",
    e.accuracy, e.majority_accuracy, e.imbalance_rule_accuracy, e.move_corr, e.n
  );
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
  let net_cfg = NetCfg {
    features: N_FEATURES,
    channels: cfg.channels,
    embed: cfg.embed,
    arch: cfg.arch.clone(),
    window: ds.window,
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
  let mut optim = adam(cfg.precision).init();
  let ces: Vec<CrossEntropyLoss> = devices
    .iter()
    .map(|d| CrossEntropyLoss::new(None, d))
    .collect();
  let mut rng = Rng::new(cfg.seed);
  let mut best: Option<(f64, Net)> = None;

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
      let target = f32_tensor(
        shard
          .iter()
          .map(|s| (dsr.delta(*s) / prep.lab.delta_std).clamp(-5.0, 5.0) as f32)
          .collect(),
        [b, 1],
        dev,
      );
      let (logits, pred) = m.forward(feed.x(i, shard));
      ces[i].forward(logits, y)
        + (pred - target)
          .square()
          .mean()
          .mul_scalar(cfg.reg_weight as f32)
    });
    if step % 50 == 0 || step == 1 {
      // reading the loss synchronises with the devices, so this rate is trustworthy
      let v = scalar(loss.clone());
      check_finite(v, cfg)?;
      println!(
        "step {step:>5}/{}  loss {v:.4}  lr {lr:.2e}  {:.0} samples/s",
        cfg.steps,
        seen as f64 / started.elapsed().as_secs_f64()
      );
    }
    let scaled = if cfg.loss_scale == 1.0 {
      loss
    } else {
      loss.mul_scalar(cfg.loss_scale)
    };
    let grads = GradientsParams::from_grads(scaled.backward(), &model);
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
      );
      print_eval(&format!("  val @ {step}"), &v);
      if best.as_ref().map_or(true, |(a, _)| v.accuracy > *a) {
        best = Some((v.accuracy, model.clone()));
      }
    }
  }

  let (best_val, best_model) =
    best.ok_or("no evaluation ran: raise --steps or lower --eval-every")?;
  let inference = best_model.valid();
  println!("\nbest validation accuracy {best_val:.3}");
  let val = evaluate(&inference, ds, &data_eval, &prep.val, &prep.lab, &rt.plain);
  let test = evaluate(&inference, ds, &data_eval, &prep.test, &prep.lab, &rt.plain);
  print_eval("validation", &val);
  print_eval(
    if cfg.holdout.is_some() {
      "test (held-out model)"
    } else {
      "test"
    },
    &test,
  );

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
    cfg.embed,
    &rt.plain,
    &sets_ref,
  );
  probe::print_suite(&suite);

  best_model.save_into(&mut BurnpackStore::from_file(out.join("model.bpk")))?;
  save_run(
    out,
    cfg,
    ds,
    split,
    &view,
    &net_cfg,
    &prep,
    serde_json::json!({
      "objective": "supervised",
      "precision": cfg.precision.name(),
      "gpus": devices.len(),
      "validation": val,
      "test": test,
      "suite": suite,
    }),
  )
}

// ---------------------------------------------------------------------------
// re-evaluating a saved run
// ---------------------------------------------------------------------------

/// Re-run the frozen-representation evaluation on a saved run (either objective).
pub fn probe_saved(run_dir: &Path, data_dir: &Path) -> Result<(), Box<dyn Error>> {
  let info: RunInfo = serde_json::from_slice(&fs::read(run_dir.join("run.json"))?)?;
  let mut net = info.net.clone();
  if net.window == 0 {
    net.window = info.window;
  }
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
  let ids = |names: &[String]| -> Vec<usize> {
    names
      .iter()
      .filter_map(|n| ds.eps.iter().position(|e| &e.name == n))
      .collect()
  };
  let split = Split {
    train: ids(&info.train),
    val: ids(&info.val),
    test: ids(&info.test),
  };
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
    norm: info.norm.clone(),
    lab: info.labels,
  };
  let data = DeviceData::upload(&ds, &info.norm, &rt.plain, &view_ids);
  let store_path = run_dir.join("model.bpk");
  let encoder: Encoder = match info.objective.as_str() {
    "masked" => {
      let mut m = MaskedNet::new(&net, &rt.plain);
      m.load_from(&mut BurnpackStore::from_file(store_path))?;
      m.enc
    }
    _ => {
      let mut m = Net::new(&net, &rt.plain);
      m.load_from(&mut BurnpackStore::from_file(store_path))?;
      m.enc
    }
  };
  let random = random_encoder(&net, &rt.plain, 1);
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
    info.net.embed,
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
