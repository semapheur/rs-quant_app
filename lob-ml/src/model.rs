//! Networks (Burn 0.22: no backend generic, the Device carries the backend).
//!
//! `Encoder`  [batch, features, time] (+ a mask channel) -> per-step states -> pooled embedding.
//! `Net`      encoder + direction and move heads: the supervised baseline.
//! `MaskedNet` encoder + a decoder that rebuilds hidden steps: self-supervised pretraining.
//! The encoder is the same type in both, so their embeddings are directly comparable.

use burn::{
  module::Module,
  nn::{
    conv::{Conv1d, Conv1dConfig},
    Linear, LinearConfig, PaddingConfig1d,
  },
  tensor::{activation::relu, DType, Device, Tensor, TensorData},
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct NetCfg {
  pub features: usize,
  pub channels: usize,
  pub embed: usize,
}

#[derive(Module, Debug)]
pub struct Encoder {
  c1: Conv1d,
  c2: Conv1d,
  c3: Conv1d,
  proj: Linear,
}

impl Encoder {
  pub fn new(cfg: &NetCfg, device: &Device) -> Self {
    let conv = |i: usize, o: usize, k: usize| {
      Conv1dConfig::new(i, o, k)
        .with_padding(PaddingConfig1d::Same)
        .init(device)
    };
    Self {
      // one extra input channel marks which steps are hidden
      c1: conv(cfg.features + 1, cfg.channels, 5),
      c2: conv(cfg.channels, cfg.channels, 5),
      c3: conv(cfg.channels, cfg.channels, 3),
      proj: LinearConfig::new(2 * cfg.channels, cfg.embed).init(device),
    }
  }

  /// Per-step states [batch, channels, time]. `mask` is [batch, 1, time], 1 where a step is hidden.
  pub fn states(&self, x: Tensor<3>, mask: Tensor<3>) -> Tensor<3> {
    let x = Tensor::cat(vec![x, mask], 1);
    let x = relu(self.c1.forward(x));
    let x = relu(self.c2.forward(x));
    relu(self.c3.forward(x))
  }

  /// Representation of a fully visible window: [batch, embed].
  pub fn embed(&self, x: Tensor<3>) -> Tensor<2> {
    let [b, _, t] = x.dims();
    let mask = Tensor::zeros([b, 1, t], &x.device());
    let s = self.states(x, mask);
    let [_, c, _] = s.dims();
    let mean = s.clone().mean_dim(2).reshape([b, c]);
    let max = s.max_dim(2).reshape([b, c]);
    relu(self.proj.forward(Tensor::cat(vec![mean, max], 1)))
  }
}

#[derive(Module, Debug)]
pub struct Net {
  pub enc: Encoder,
  dir: Linear,
  mv: Linear,
}

impl Net {
  pub fn new(cfg: &NetCfg, device: &Device) -> Self {
    Self {
      enc: Encoder::new(cfg, device),
      dir: LinearConfig::new(cfg.embed, 3).init(device),
      mv: LinearConfig::new(cfg.embed, 1).init(device),
    }
  }

  /// (direction logits [b, 3], move estimate [b, 1])
  pub fn forward(&self, x: Tensor<3>) -> (Tensor<2>, Tensor<2>) {
    let e = self.enc.embed(x);
    (self.dir.forward(e.clone()), self.mv.forward(e))
  }
}

#[derive(Module, Debug)]
pub struct MaskedNet {
  pub enc: Encoder,
  dec: Conv1d,
}

impl MaskedNet {
  pub fn new(cfg: &NetCfg, device: &Device) -> Self {
    Self {
      enc: Encoder::new(cfg, device),
      dec: Conv1dConfig::new(cfg.channels, cfg.features, 1).init(device),
    }
  }

  /// Rebuild all features at every step from a window whose masked steps were zeroed.
  pub fn reconstruct(&self, x_masked: Tensor<3>, mask: Tensor<3>) -> Tensor<3> {
    self.dec.forward(self.enc.states(x_masked, mask))
  }
}

/// A float tensor from host data, in the device's default float dtype (f32 unless the
/// device was configured for bf16 or f16, see `precision.rs`).
pub fn f32_tensor<const D: usize>(data: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
  Tensor::from_data(TensorData::new(data, shape), device)
}

/// Read a tensor back to the host as f32, whatever dtype it computes in.
pub fn to_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
  t.cast(DType::F32)
    .into_data()
    .try_to_vec::<f32>()
    .expect("tensor is not f32")
}

pub fn scalar(t: Tensor<1>) -> f32 {
  to_vec(t)[0]
}
