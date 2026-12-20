//! Self-supervised pretraining by masked-step modelling.
//!
//! Spans of steps in each window are hidden (features zeroed, mask channel set) and the
//! network must rebuild all features there from the surrounding context. No labels are
//! used. What the encoder has to learn to do this well is how the book and the order flow
//! normally evolve, which is what we then test with the frozen probes in `probe.rs`.
//!
//! Loss scale: inputs are standardised, so always predicting the mean scores 1.0.
//! Anything below 1.0 is real reconstruction skill.
//!
//! Everything except choosing the mask positions runs on the devices: windows are gathered
//! from the device-resident data, masked, passed through the network and scored there.
//! Streaming, multi-GPU and precision work exactly as for the supervised objective.

use crate::dataset::{Dataset, Sample, Split};
use crate::engine::{parallel_loss, Feed, Runtime};
use crate::features::N_FEATURES;
use crate::gpu::{DeviceData, EVAL_BATCH};
use crate::model::{f32_tensor, scalar, MaskedNet, NetCfg};
use crate::probe;
use crate::rng::Rng;
use crate::train::{
  adam, check_finite, eval_sets, eval_view, lr_at, prepare, random_encoder, save_run, stream_cfg,
  TrainCfg,
};
use burn::{
  module::Module,
  optim::GradientsParams,
  tensor::{Device, Tensor},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use std::{error::Error, fs, path::Path, time::Instant};

/// Hide about `ratio` of the steps of each window, in contiguous spans of `span` steps.
/// Returns [batch, time], 1.0 where hidden.
pub fn make_mask(rng: &mut Rng, b: usize, t: usize, ratio: f64, span: usize) -> Vec<f32> {
  let mut m = vec![0f32; b * t];
  let target = ((ratio * t as f64).ceil() as usize).clamp(1, t);
  for i in 0..b {
    let (mut count, mut guard) = (0usize, 0usize);
    while count < target && guard < 200 {
      guard += 1;
      let start = rng.below(t);
      for j in start..(start + span.max(1)).min(t) {
        if m[i * t + j] == 0.0 {
          m[i * t + j] = 1.0;
          count += 1;
        }
      }
    }
  }
  m
}

/// Masked reconstruction error on a batch: (summed squared error on hidden entries, number of
/// hidden entries), both as one-element tensors so training can differentiate through them.
fn masked_error(
  model: &MaskedNet,
  x: Tensor<3>,
  mask_host: Vec<f32>,
  device: &Device,
) -> (Tensor<1>, Tensor<1>) {
  let [b, f, t] = x.dims();
  let mask = f32_tensor(mask_host, [b, 1, t], device);
  let full = mask.clone().expand([b, f, t]);
  let x_in = x.clone() * full.clone().neg().add_scalar(1.0); // zero the hidden steps
  let pred = model.reconstruct(x_in, mask);
  let num = ((pred - x).square() * full.clone()).sum();
  (num, full.sum())
}

/// Masked loss over a set of samples, with fixed masks so values are comparable across calls.
fn masked_loss(
  model: &MaskedNet,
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
    let (n, d) = masked_error(model, data.x(chunk, device), mask, device);
    num += scalar(n) as f64;
    den += scalar(d) as f64;
  }
  num / den.max(1.0)
}

pub fn train_masked(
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
    n_moves: 1,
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

  let mut model = MaskedNet::new(&net_cfg, &devices[0]);
  println!(
    "architecture {}: {} parameters",
    cfg.arch.name,
    model.num_params()
  );
  let mut optim = adam(cfg).init();
  let mut rng = Rng::new(cfg.seed);
  let mut best: Option<(f64, MaskedNet)> = None;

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
    "masked on {} device(s), precision {}; {}",
    devices.len(),
    cfg.precision.name(),
    feed.describe()
  );
  let (started, mut seen) = (Instant::now(), 0usize);

  for step in 1..=cfg.steps {
    let lr = lr_at(cfg, step);
    let shards = feed.shards(ds, cfg.batch, &mut rng)?;
    seen += shards.iter().map(|s| s.len()).sum::<usize>();
    // each device gets its own masks; the masks are the only host-side randomness
    let masks: Vec<Vec<f32>> = shards
      .iter()
      .map(|s| make_mask(&mut rng, s.len(), ds.window, cfg.mask_ratio, cfg.mask_span))
      .collect();
    let loss = parallel_loss(&model, devices, &shards, |i, m, shard| {
      let (num, den) = masked_error(m, feed.x(i, shard), masks[i].clone(), &devices[i]);
      num / den.add_scalar(1e-6)
    });
    if step % 50 == 0 || step == 1 {
      // reading the loss synchronises with the devices, so this rate is trustworthy
      let v = scalar(loss.clone());
      check_finite(v, cfg)?;
      println!(
        "step {step:>5}/{}  masked loss {v:.4}  lr {lr:.2e}  {:.0} samples/s",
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
      let v = masked_loss(
        &model.valid(),
        &data_eval,
        &prep.val,
        cfg,
        ds.window,
        &rt.plain,
      );
      println!("  val @ {step}: masked loss {v:.4} (1.0 = no better than predicting the mean)");
      if best.as_ref().map_or(true, |(a, _)| v < *a) {
        best = Some((v, model.clone()));
      }
    }
  }

  let (best_val, best_model) =
    best.ok_or("no evaluation ran: raise --steps or lower --eval-every")?;
  let inference = best_model.valid();
  let test_loss = masked_loss(
    &inference, &data_eval, &prep.test, cfg, ds.window, &rt.plain,
  );
  println!("\nbest validation masked loss {best_val:.4}; test {test_loss:.4}");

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
      "objective": "masked",
      "precision": cfg.precision.name(),
      "gpus": devices.len(),
      "validation_masked_loss": best_val,
      "test_masked_loss": test_loss,
      "suite": suite,
    }),
  )
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn mask_hides_about_the_requested_share_in_spans() {
    let mut rng = Rng::new(1);
    let (b, t) = (200, 50);
    let m = make_mask(&mut rng, b, t, 0.3, 5);
    for i in 0..b {
      let hidden = m[i * t..(i + 1) * t].iter().filter(|v| **v > 0.0).count();
      assert!((15..=25).contains(&hidden), "hidden {hidden}");
    }
  }
}
