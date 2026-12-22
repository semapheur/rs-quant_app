//! Joint-embedding predictive pretraining (I-JEPA style, on time): hidden spans of a window are
//! predicted in the REPRESENTATION space of an EMA target encoder that sees the whole window.
//! No feature reconstruction, so nothing to gain from arithmetic on derived columns.
//!
//! Collapse watch: the EMA target and the predictor asymmetry prevent it in practice, but a
//! constant representation also scores a low loss. Watch "state spread" (std of pooled states
//! across a batch): it should stay near its initial value, not drift to 0. The probe table
//! (gain over the random encoder) is the real test.
//!
//! The JEPA loss is NOT comparable across steps (the target moves), so the FINAL model is kept,
//! not the one with the best loss.

use crate::blocks::{positions, AttnBlock, Block};
use crate::dataset::{Dataset, Sample, Split};
use crate::engine::{parallel_loss, Feed, Runtime};
use crate::features::N_FEATURES;
use crate::gpu::{DeviceData, EVAL_BATCH};
use crate::masked::{input_mask, make_mask};
use crate::model::{f32_tensor, scalar, Encoder, NetCfg};
use crate::probe;
use crate::rng::Rng;
use crate::train::{
  adam, check_finite, eval_sets, eval_view, lr_at, prepare, random_encoder, save_run, stream_cfg,
  TrainCfg,
};
use burn::{
  module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId},
  nn::conv::{Conv1d, Conv1dConfig},
  optim::GradientsParams,
  tensor::{Device, Tensor},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use std::{collections::HashMap, error::Error, f64::consts::PI, fs, path::Path, time::Instant};

#[derive(Module, Debug)]
pub struct Predictor {
  blocks: Vec<Block>,
  out: Conv1d,
}

impl Predictor {
  pub fn new(c: usize, device: &Device) -> Self {
    let heads = [4usize, 2, 1].into_iter().find(|h| c % h == 0).unwrap();
    Self {
      blocks: (0..2)
        .map(|_| Block::Attn(AttnBlock::new(c, heads, 2, device)))
        .collect(),
      out: Conv1dConfig::new(c, c, 1).init(device),
    }
  }

  /// [batch, channels, time] -> [batch, channels, time]
  pub fn forward(&self, s: Tensor<3>) -> Tensor<3> {
    let [_, c, t] = s.dims();
    let pos = positions(c, t, &s.device());
    let mut s = s + pos;
    for b in &self.blocks {
      s = b.forward(s);
    }
    self.out.forward(s)
  }
}

#[derive(Module, Debug)]
pub struct JepaNet {
  pub enc: Encoder,
  pub pred: Predictor,
}

impl JepaNet {
  pub fn new(cfg: &NetCfg, device: &Device) -> Self {
    Self {
      enc: Encoder::new(cfg, device),
      pred: Predictor::new(cfg.width(), device),
    }
  }
}

// ------------------------------------------------------------------ EMA of the target encoder

struct Collect(HashMap<ParamId, Tensor<1>>);

impl ModuleVisitor for Collect {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    let t = param.val().detach();
    let n: usize = t.dims().iter().product();
    self.0.insert(param.id, t.reshape([n]));
  }
}

struct Blend<'a> {
  online: &'a HashMap<ParamId, Tensor<1>>,
  m: f32,
}

impl ModuleMapper for Blend<'_> {
  fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
    let (id, t, mapper) = param.consume();
    let t = match self.online.get(&id) {
      Some(o) => {
        let dims = t.dims();
        t.mul_scalar(self.m) + o.clone().reshape(dims).mul_scalar(1.0 - self.m)
      }
      None => t,
    };
    Param::from_mapped_value(id, t, mapper)
  }
}

/// target <- m * target + (1 - m) * online. A clone keeps its ParamIds, which is how the two
/// encoders are matched.
fn ema_update(target: Encoder, online: &Encoder, m: f32) -> Encoder {
  let mut c = Collect(HashMap::new());
  online.visit(&mut c);
  target.map(&mut Blend { online: &c.0, m })
}

/// Momentum rises from `cfg.ema` to 1 along a cosine, as in I-JEPA / BYOL.
fn ema_momentum(cfg: &TrainCfg, step: usize) -> f32 {
  let p = step as f64 / cfg.steps.max(1) as f64;
  (1.0 - (1.0 - cfg.ema) * 0.5 * (1.0 + (PI * p).cos())) as f32
}

// ------------------------------------------------------------------ loss

/// Normalise each step's state vector over channels (the target scale then cannot shrink).
fn norm_channels(x: Tensor<3>) -> Tensor<3> {
  let c = x.clone() - x.mean_dim(1);
  let var = (c.clone() * c.clone()).mean_dim(1);
  c / (var + 1e-5).sqrt()
}

/// (summed squared error on hidden steps, number of hidden entries), as for `masked_error`.
fn jepa_error(
  net: &JepaNet,
  target: &Encoder,
  x: Tensor<3>,
  step_mask: Vec<f32>,
  device: &Device,
) -> (Tensor<1>, Tensor<1>) {
  let [b, f, t] = x.dims();
  let hide = f32_tensor(input_mask(&step_mask, b, t), [b, f, t], device);
  let mask = f32_tensor(step_mask, [b, 1, t], device);
  let x_in = x.clone() * hide.neg().add_scalar(1.0);
  let pred = net.pred.forward(net.enc.states(x_in, mask.clone()));
  let tgt = norm_channels(target.states(x, Tensor::zeros([b, 1, t], device)).detach());
  let c = pred.dims()[1];
  let num = ((pred - tgt).square() * mask.clone()).sum();
  (num, mask.sum().mul_scalar(c as f32))
}

fn jepa_loss(
  net: &JepaNet,
  target: &Encoder,
  data: &DeviceData,
  samples: &[Sample],
  cfg: &TrainCfg,
  window: usize,
  device: &Device,
) -> f64 {
  let mut rng = Rng::new(12345);
  let (mut num, mut den) = (0f64, 0f64);
  for chunk in samples.chunks(EVAL_BATCH) {
    let mask = make_mask(&mut rng, chunk.len(), window, cfg.mask_ratio, cfg.mask_span);
    let (n, d) = jepa_error(net, target, data.x(chunk, device), mask, device);
    num += scalar(n) as f64;
    den += scalar(d) as f64;
  }
  num / den.max(1.0)
}

/// Mean std (over a batch) of each channel of the pooled state: collapse shows as a fall to ~0.
fn state_spread(enc: &Encoder, data: &DeviceData, samples: &[Sample], device: &Device) -> f32 {
  let chunk = &samples[..samples.len().min(EVAL_BATCH)];
  let x = data.x(chunk, device);
  let [b, _, t] = x.dims();
  let s = enc.states(x, Tensor::zeros([b, 1, t], device));
  let [_, c, _] = s.dims();
  let p = s.mean_dim(2).reshape([b, c]);
  let d = p.clone() - p.mean_dim(0);
  scalar((d.clone() * d).mean_dim(0).sqrt().mean())
}

// ------------------------------------------------------------------ training

pub fn train_jepa(
  ds: &mut Dataset,
  split: &Split,
  cfg: &TrainCfg,
  out: &Path,
) -> Result<(), Box<dyn Error>> {
  if cfg.gpus > 1 {
    return Err("--gpus above 1 is not supported for the jepa objective yet (the target encoder is not replicated)".into());
  }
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
    n_moves: 1,
  };
  let devices = &rt.train_devices;

  let mut model = JepaNet::new(&net_cfg, &devices[0]);
  let mut target = model.enc.clone().no_grad();
  println!(
    "architecture {}: {} parameters (encoder + predictor), EMA {} -> 1",
    cfg.arch.name,
    model.num_params(),
    cfg.ema
  );
  let mut optim = adam(cfg).init();
  let mut rng = Rng::new(cfg.seed);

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
  let spread0 = state_spread(&model.valid().enc, &data_eval, &prep.val, &rt.plain);
  println!(
    "jepa; {}; initial state spread {spread0:.4}",
    feed.describe()
  );
  let (started, mut seen) = (Instant::now(), 0usize);

  for step in 1..=cfg.steps {
    let lr = lr_at(cfg, step);
    let shards = feed.shards(ds, cfg.batch, &mut rng)?;
    seen += shards.iter().map(|s| s.len()).sum::<usize>();
    let masks: Vec<Vec<f32>> = shards
      .iter()
      .map(|s| make_mask(&mut rng, s.len(), ds.window, cfg.mask_ratio, cfg.mask_span))
      .collect();
    let loss = parallel_loss(&model, devices, &shards, |i, m, shard| {
      let (num, den) = jepa_error(m, &target, feed.x(i, shard), masks[i].clone(), &devices[i]);
      num / den.add_scalar(1e-6)
    });
    if step % 50 == 0 || step == 1 {
      let v = scalar(loss.clone());
      check_finite(v, cfg)?;
      println!(
        "step {step:>5}/{}  jepa loss {v:.4}  lr {lr:.2e}  ema {:.4}  {:.0} samples/s",
        cfg.steps,
        ema_momentum(cfg, step),
        seen as f64 / started.elapsed().as_secs_f64()
      );
    }
    let scaled = if cfg.loss_scale == 1.0 {
      loss
    } else {
      loss.mul_scalar(cfg.loss_scale)
    };
    let grads = GradientsParams::from_grads(scaled.backward(), &model);
    if step == 1 && grads.is_empty() {
      return Err("no gradients reached the model parameters".into());
    }
    model = optim.step(lr, model, grads);
    target = ema_update(target, &model.enc, ema_momentum(cfg, step));

    if step % cfg.eval_every == 0 || step == cfg.steps {
      let (inf, tgt) = (model.valid(), target.valid());
      let v = jepa_loss(&inf, &tgt, &data_eval, &prep.val, cfg, ds.window, &rt.plain);
      let sp = state_spread(&inf.enc, &data_eval, &prep.val, &rt.plain);
      println!(
        "  val @ {step}: jepa loss {v:.4}, state spread {sp:.4} (initial {spread0:.4}; near 0 = collapse)"
      );
    }
  }

  // the target moves, so losses at different steps are not comparable: keep the final model
  let inference = model.valid();
  let tgt = target.valid();
  let val_loss = jepa_loss(
    &inference, &tgt, &data_eval, &prep.val, cfg, ds.window, &rt.plain,
  );
  let test_loss = jepa_loss(
    &inference, &tgt, &data_eval, &prep.test, cfg, ds.window, &rt.plain,
  );
  let spread = state_spread(&inference.enc, &data_eval, &prep.val, &rt.plain);
  println!(
    "\nfinal jepa loss: validation {val_loss:.4}, test {test_loss:.4}; state spread {spread:.4}"
  );

  model.save_into(&mut BurnpackStore::from_file(out.join("model.bpk")))?;
  let mut metrics = serde_json::json!({
    "objective": "jepa",
    "precision": cfg.precision.name(),
    "gpus": 1,
    "ema": cfg.ema,
    "mask_scheme": "v2-no-shortcuts",
    "validation_jepa_loss": val_loss,
    "test_jepa_loss": test_loss,
    "state_spread": spread,
    "state_spread_initial": spread0,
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
