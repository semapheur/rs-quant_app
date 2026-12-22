//! Networks (Burn 0.22: no backend generic, the Device carries the backend).
//!
//! `Encoder`  [batch, features, time] (+ a mask channel) -> per-step states -> pooled embedding.
//!            Its layers come from `NetCfg::arch` (see `arch.rs`, `blocks.rs`).
//! `Net`      encoder + direction and move heads: the supervised baseline.
//! `MaskedNet` encoder + a decoder that rebuilds hidden steps: self-supervised pretraining.
//! The encoder is the same type in both, so their embeddings are directly comparable.

use crate::arch::{ArchSpec, LayerSpec, Pool, Stem};
use crate::blocks::{positions, AttnBlock, Block, ConvBlock, MambaBlock};
use crate::feature::{BinBlock, FeatureBlock, SwigluBlock};
use crate::ssd::{SsdBlock, SsdOpts};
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
  /// model width (already resolved from --channels / the arch file)
  pub channels: usize,
  pub embed: usize,
  /// older run.json files have no arch and get the default cnn preset
  #[serde(default)]
  pub arch: ArchSpec,
  /// steps per sample; feature attention and BiN are tied to it (0 in runs saved before it existed)
  #[serde(default)]
  pub window: usize,
  /// move-regression heads: one per horizon (the primary first)
  #[serde(default = "one")]
  pub n_moves: usize,
}

fn one() -> usize {
  1
}

impl NetCfg {
  /// Width of the tensors the blocks see (features + mask channel with an identity stem).
  pub fn width(&self) -> usize {
    self.arch.width(self.channels, self.features)
  }

  pub fn pooled_width(&self) -> usize {
    if self.arch.pool == Pool::MeanMax {
      2 * self.width()
    } else {
      self.width()
    }
  }
}

#[derive(Module, Debug)]
pub struct Encoder {
  stem: Option<Conv1d>,
  blocks: Vec<Block>,
  pool: usize,
  needs_pos: bool,
}

impl Encoder {
  /// The spec must have passed `ArchSpec::validate(cfg.channels)`.
  pub fn new(cfg: &NetCfg, device: &Device) -> Self {
    let (c, a) = (cfg.width(), &cfg.arch);
    let mut blocks = Vec::new();
    for l in &a.layers {
      for _ in 0..l.repeat() {
        blocks.push(match *l {
          LayerSpec::Conv { kernel, .. } => Block::Conv(ConvBlock::new(c, kernel, device)),
          LayerSpec::Attention { heads, ff_mult, .. } => {
            Block::Attn(AttnBlock::new(c, heads, ff_mult, device))
          }
          LayerSpec::Mamba {
            d_state,
            expand,
            d_conv,
            bidirectional,
            ..
          } => Block::Mamba(MambaBlock::new(
            c,
            d_state,
            expand,
            d_conv,
            bidirectional,
            device,
          )),
          LayerSpec::Mamba2 {
            heads,
            d_state,
            expand,
            d_conv,
            chunk,
            bidirectional,
            ..
          } => Block::Ssd(SsdBlock::new(
            c,
            SsdOpts::mamba2(heads, d_state, expand, d_conv, chunk),
            bidirectional,
            device,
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
            bidirectional,
            ..
          } => {
            let opts = SsdOpts::mamba3(
              heads,
              d_state,
              expand,
              rank,
              trapezoid,
              rope,
              conv.then_some(d_conv),
              chunk,
            );
            Block::Ssd(SsdBlock::new(c, opts, bidirectional, device))
          }
          LayerSpec::Feature {
            heads,
            dim,
            ff_mult,
            ..
          } => Block::Feature(FeatureBlock::new(
            c, cfg.window, heads, dim, ff_mult, device,
          )),
          LayerSpec::Bin {} => Block::Bin(BinBlock::new(c, cfg.window, device)),
          LayerSpec::Swiglu { ff_mult, .. } => Block::Swiglu(SwigluBlock::new(c, ff_mult, device)),
        });
      }
    }
    Self {
      // one extra input channel marks which steps are hidden
      stem: (a.stem == Stem::Conv).then(|| {
        Conv1dConfig::new(cfg.features + 1, c, a.stem_kernel)
          .with_padding(PaddingConfig1d::Same)
          .init(device)
      }),
      blocks,
      pool: a.pool.code(),
      needs_pos: a.has_attention(),
    }
  }

  /// Per-step states [batch, channels, time]. `mask` is [batch, 1, time], 1 where a step is hidden.
  pub fn states(&self, x: Tensor<3>, mask: Tensor<3>) -> Tensor<3> {
    let x = Tensor::cat(vec![x, mask], 1);
    let mut s = match &self.stem {
      Some(stem) => stem.forward(x),
      None => x,
    };
    if self.needs_pos {
      let [_, c, t] = s.dims();
      let pos = positions(c, t, &s.device());
      s = s + pos;
    }
    for b in &self.blocks {
      s = b.forward(s);
    }
    s
  }

  /// Representation of a fully visible window: [batch, embed].
  pub fn pooled(&self, x: Tensor<3>) -> Tensor<2> {
    let [b, _, t] = x.dims();
    let mask = Tensor::zeros([b, 1, t], &x.device());
    let s = self.states(x, mask);
    let [_, c, _] = s.dims();
    let pooled = match self.pool {
      0 => Tensor::cat(
        vec![
          s.clone().mean_dim(2).reshape([b, c]),
          s.max_dim(2).reshape([b, c]),
        ],
        1,
      ),
      1 => s.mean_dim(2).reshape([b, c]),
      _ => s.narrow(2, t - 1, 1).reshape([b, c]),
    };
    pooled
  }
}

/// The task heads, separate from the encoder so the encoder can be frozen (gradients taken
/// from `Heads` only) while they warm up on a pretrained encoder.
#[derive(Module, Debug)]
pub struct Heads {
  proj: Linear,
  dir: Linear,
  mv: Linear,
}

impl Heads {
  pub fn new(cfg: &NetCfg, device: &Device) -> Self {
    Self {
      proj: LinearConfig::new(cfg.pooled_width(), cfg.embed).init(device),
      dir: LinearConfig::new(cfg.embed, 3).init(device),
      mv: LinearConfig::new(cfg.embed, cfg.n_moves.max(1)).init(device),
    }
  }

  /// (direction logits [b, 3], move estimates [b, n_moves])
  pub fn forward(&self, pooled: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
    let e = relu(self.proj.forward(pooled));
    (self.dir.forward(e.clone()), self.mv.forward(e))
  }
}

#[derive(Module, Debug)]
pub struct Net {
  pub enc: Encoder,
  pub heads: Heads,
}

impl Net {
  pub fn new(cfg: &NetCfg, device: &Device) -> Self {
    Self {
      enc: Encoder::new(cfg, device),
      heads: Heads::new(cfg, device),
    }
  }

  /// (direction logits [b, 3], move estimates [b, n_moves])
  pub fn forward(&self, x: Tensor<3>) -> (Tensor<2>, Tensor<2>) {
    self.heads.forward(self.enc.pooled(x))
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
      dec: Conv1dConfig::new(cfg.width(), cfg.features, 1).init(device),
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

#[cfg(test)]
mod tests {
  use super::*;
  use crate::arch::{preset, PRESETS};
  use crate::features::N_FEATURES;

  #[test]
  fn every_preset_builds_and_embeds() {
    let dev = Device::default();
    for name in PRESETS {
      let cfg = NetCfg {
        features: N_FEATURES,
        channels: 16,
        embed: 8,
        arch: preset(name).unwrap(),
        window: 12,
        n_moves: 1,
      };
      cfg.arch.validate(cfg.width(), cfg.window).unwrap();
      let enc = Encoder::new(&cfg, &dev);
      let x = Tensor::zeros([2, N_FEATURES, 12], &dev);
      assert_eq!(enc.pooled(x).dims(), [2, 8], "{name}");
    }
  }
}
