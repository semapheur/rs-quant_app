//! The training runtime shared by both objectives: devices, the data feed, and
//! data-parallel loss.
//!
//! Multi-GPU is synchronous data parallelism done with Burn's autodiff itself. Every step the
//! model is copied to each device (`to_device` keeps it inside the autodiff graph), each device
//! computes the loss on its own shard of the batch, the shard losses are moved to the first
//! device and summed (each weighted by its share of the batch), and ONE backward pass flows
//! gradients back through the copies and adds them up on the first device's parameters. The
//! optimiser then updates only those parameters, and next step's copies see the new values.
//! There is no collective-communication code to get wrong, and with one device none of it runs.

use crate::dataset::{Dataset, Sample};
use crate::gpu::DeviceData;
use crate::precision::{self, Precision};
use crate::rng::Rng;
use burn::{
  module::Module,
  tensor::{Device, Tensor},
};
use std::error::Error;

// ---------------------------------------------------------------------------
// devices
// ---------------------------------------------------------------------------

pub struct Runtime {
  /// one autodiff device per GPU in use; index 0 is the master that owns the parameters
  pub train_devices: Vec<Device>,
  /// device 0 without autodiff: evaluation, probes, checkpoints
  pub plain: Device,
}

#[cfg(feature = "cuda")]
fn gpu_devices(n: usize) -> Result<Vec<Device>, String> {
  Ok((0..n).map(Device::cuda).collect())
}

#[cfg(all(feature = "wgpu", not(feature = "cuda")))]
fn gpu_devices(n: usize) -> Result<Vec<Device>, String> {
  Ok(
    (0..n)
      .map(|i| Device::wgpu(burn::tensor::DeviceKind::DiscreteGpu(i)))
      .collect(),
  )
}

#[cfg(not(any(feature = "cuda", feature = "wgpu")))]
fn gpu_devices(_n: usize) -> Result<Vec<Device>, String> {
  Err("--gpus above 1 needs a GPU build: add LOB_ML_FLAGS=\"--features cuda\" (or wgpu)".into())
}

impl Runtime {
  /// Must run before any tensor is created: it sets the devices' default dtype.
  pub fn new(gpus: usize, precision: Precision, seed: u64) -> Result<Self, String> {
    let mut base = if gpus <= 1 {
      vec![Device::default()]
    } else {
      gpu_devices(gpus)?
    };
    for d in &mut base {
      precision::configure(d, precision)?;
    }
    let plain = base[0].clone();
    let train_devices: Vec<Device> = base.into_iter().map(|d| d.autodiff()).collect();
    for (i, d) in train_devices.iter().enumerate() {
      d.seed(seed.wrapping_add(i as u64));
    }
    Ok(Self {
      train_devices,
      plain,
    })
  }
}

// ---------------------------------------------------------------------------
// data-parallel loss
// ---------------------------------------------------------------------------

/// The mean loss over a batch that is split into one shard per device.
/// `f(device_index, model_on_that_device, shard)` returns the mean loss on its shard.
pub fn parallel_loss<M, F>(model: &M, devices: &[Device], shards: &[Vec<Sample>], f: F) -> Tensor<1>
where
  M: Module,
  F: Fn(usize, &M, &[Sample]) -> Tensor<1>,
{
  let total: usize = shards.iter().map(|s| s.len()).sum();
  let mut sum: Option<Tensor<1>> = None;
  for (i, shard) in shards.iter().enumerate() {
    if shard.is_empty() {
      continue;
    }
    let weight = shard.len() as f32 / total as f32;
    let loss = if i == 0 {
      f(0, model, shard).mul_scalar(weight)
    } else {
      // a copy of the model on device i, still connected to the master's parameters
      let replica = model.clone().to_device(&devices[i]);
      f(i, &replica, shard)
        .mul_scalar(weight)
        .to_device(&devices[0])
    };
    sum = Some(match sum {
      Some(s) => s + loss,
      None => loss,
    });
  }
  sum.expect("empty batch")
}

// ---------------------------------------------------------------------------
// the data feed
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct StreamCfg {
  /// training episodes resident (in RAM and on every device) at a time
  pub pool_episodes: usize,
  /// steps to train on one pool before swapping in a fresh random one
  pub pool_steps: usize,
}

/// Supplies training batches, one shard per device.
///
/// Resident mode: every training episode is uploaded once. Streaming mode: only a pool of
/// episodes is resident; after `pool_steps` steps the pool is replaced by a fresh random one,
/// so host and device memory are bounded by the pool, not the dataset.
pub struct Feed {
  devices: Vec<Device>,
  norm: crate::dataset::Norm,
  data: Vec<DeviceData>,
  train_eps: Vec<usize>,
  samples: Vec<Sample>,
  stream: Option<StreamCfg>,
  pool: Vec<usize>,
  steps_left: usize,
  /// episodes whose features must stay in memory (the evaluation set)
  pinned: Vec<bool>,
}

impl Feed {
  pub fn new(
    ds: &mut Dataset,
    train_eps: Vec<usize>,
    pinned_eps: &[usize],
    norm: &crate::dataset::Norm,
    devices: &[Device],
    stream: Option<StreamCfg>,
    rng: &mut Rng,
  ) -> Result<Self, Box<dyn Error>> {
    let mut pinned = vec![false; ds.eps.len()];
    for &e in pinned_eps {
      pinned[e] = true;
    }
    let mut feed = Feed {
      devices: devices.to_vec(),
      norm: norm.clone(),
      data: Vec::new(),
      train_eps,
      samples: Vec::new(),
      stream,
      pool: Vec::new(),
      steps_left: 0,
      pinned,
    };
    if feed.stream.is_some() {
      feed.rotate(ds, rng)?;
    } else {
      let ids = feed.train_eps.clone();
      ds.load_feats(&ids)?;
      feed.data = devices
        .iter()
        .map(|d| DeviceData::upload(ds, norm, d, &ids))
        .collect();
      feed.samples = ds.samples(&ids, 1);
      if feed.samples.is_empty() {
        return Err("the training episodes have no valid samples".into());
      }
    }
    Ok(feed)
  }

  /// Replace the pool with a fresh random one.
  fn rotate(&mut self, ds: &mut Dataset, rng: &mut Rng) -> Result<(), Box<dyn Error>> {
    let cfg = self.stream.expect("rotate is only used when streaming");
    // free the old pool first so peak memory is one pool, not two
    self.data.clear();
    let old = std::mem::take(&mut self.pool);
    let droppable: Vec<usize> = old.into_iter().filter(|&e| !self.pinned[e]).collect();
    ds.unload(&droppable);

    let mut ids = self.train_eps.clone();
    rng.shuffle(&mut ids);
    ids.truncate(cfg.pool_episodes.max(1));
    ids.sort_unstable();
    ds.load_feats(&ids)?;
    self.data = self
      .devices
      .iter()
      .map(|d| DeviceData::upload(ds, &self.norm, d, &ids))
      .collect();
    self.samples = ds.samples(&ids, 1);
    if self.samples.is_empty() {
      return Err("a streamed pool has no valid samples: raise --pool-episodes".into());
    }
    self.pool = ids;
    self.steps_left = cfg.pool_steps.max(1);
    Ok(())
  }

  /// The next batch, `batch` samples in total, split into one shard per device.
  pub fn shards(
    &mut self,
    ds: &mut Dataset,
    batch: usize,
    rng: &mut Rng,
  ) -> Result<Vec<Vec<Sample>>, Box<dyn Error>> {
    if self.stream.is_some() {
      if self.steps_left == 0 {
        self.rotate(ds, rng)?;
      }
      self.steps_left -= 1;
    }
    let n = self.devices.len();
    let per = batch.div_ceil(n).max(1);
    Ok(
      (0..n)
        .map(|_| {
          (0..per)
            .map(|_| self.samples[rng.below(self.samples.len())])
            .collect()
        })
        .collect(),
    )
  }

  /// Input windows for a shard, gathered on device `dev`.
  pub fn x(&self, dev: usize, shard: &[Sample]) -> Tensor<3> {
    self.data[dev].x(shard, &self.devices[dev])
  }

  pub fn describe(&self) -> String {
    match self.stream {
      Some(c) => format!(
        "streaming: {} training episodes at a time, swapped every {} steps",
        c.pool_episodes, c.pool_steps
      ),
      None => format!(
        "resident: all {} training episodes on each device",
        self.train_eps.len()
      ),
    }
  }
}
