//! Blocks that work on [batch, channels, time] directly: TLOB-style feature-axis attention and
//! bilinear normalisation (article_berti_kasneci_2025), and a SwiGLU MLP (the partner of Mamba-3).
//!
//! Feature attention treats every channel as a token whose embedding is its whole time series
//! (a Linear from the window length), so the attention matrix says how channels relate. With
//! `stem = "identity"` the channels are the raw LOB features (price offsets, log sizes, flow);
//! otherwise they are learned channels. A learned [channels, time] embedding gives each token an
//! identity. It needs the fixed window length, so these layers are tied to --window.

use burn::{
  module::{Module, Param},
  nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig},
  tensor::{
    activation::{gelu, silu, softmax},
    Device, Tensor,
  },
};

#[derive(Module, Debug)]
pub struct FeatureBlock {
  n1: LayerNorm,
  qkv: Linear,
  out: Linear,
  n2: LayerNorm,
  ff1: Linear,
  ff2: Linear,
  embed: Param<Tensor<2>>,
  heads: usize,
  dim: usize,
}

impl FeatureBlock {
  pub fn new(
    channels: usize,
    window: usize,
    heads: usize,
    dim: usize,
    ff_mult: usize,
    dev: &Device,
  ) -> Self {
    Self {
      n1: LayerNormConfig::new(window).init(dev),
      qkv: LinearConfig::new(window, 3 * dim).init(dev),
      out: LinearConfig::new(dim, window).init(dev),
      n2: LayerNormConfig::new(window).init(dev),
      ff1: LinearConfig::new(window, ff_mult * window).init(dev),
      ff2: LinearConfig::new(ff_mult * window, window).init(dev),
      embed: Param::from_tensor(Tensor::zeros([channels, window], dev)),
      heads,
      dim,
    }
  }

  /// x: [batch, channels, time]
  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    let [b, c, t] = x.dims();
    let (h, dm) = (self.heads, self.dim);
    let dh = dm / h;
    let x = x + self.embed.val().reshape([1, c, t]);
    let qkv = self.qkv.forward(self.n1.forward(x.clone())); // [b, c, 3dm]
    let split = |i: usize| {
      qkv
        .clone()
        .narrow(2, i * dm, dm)
        .reshape([b, c, h, dh])
        .swap_dims(1, 2)
    };
    let (q, k, v) = (split(0), split(1), split(2)); // [b, h, c, dh]
    let att = softmax(
      q.matmul(k.swap_dims(2, 3)).div_scalar((dh as f32).sqrt()),
      3,
    );
    let o = att.matmul(v).swap_dims(1, 2).reshape([b, c, dm]);
    let x = x + self.out.forward(o);
    let f = self
      .ff2
      .forward(gelu(self.ff1.forward(self.n2.forward(x.clone()))));
    x + f
  }
}

/// BiN: normalise each channel over time and each step over channels, each with its own learned
/// scale and shift, then mix the two with learned weights.
#[derive(Module, Debug)]
pub struct BinBlock {
  g_t: Param<Tensor<1>>,
  b_t: Param<Tensor<1>>,
  g_f: Param<Tensor<1>>,
  b_f: Param<Tensor<1>>,
  mix: Param<Tensor<1>>,
}

fn standardise(x: Tensor<3>, dim: usize) -> Tensor<3> {
  let c = x.clone() - x.mean_dim(dim);
  let var = (c.clone() * c.clone()).mean_dim(dim);
  c / (var + 1e-5).sqrt()
}

impl BinBlock {
  pub fn new(channels: usize, window: usize, dev: &Device) -> Self {
    Self {
      g_t: Param::from_tensor(Tensor::ones([channels], dev)),
      b_t: Param::from_tensor(Tensor::zeros([channels], dev)),
      g_f: Param::from_tensor(Tensor::ones([window], dev)),
      b_f: Param::from_tensor(Tensor::zeros([window], dev)),
      mix: Param::from_tensor(Tensor::<1>::ones([2], dev).mul_scalar(0.5)),
    }
  }

  /// x: [batch, channels, time]
  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    let [_, c, t] = x.dims();
    let over_time = standardise(x.clone(), 2) * self.g_t.val().reshape([1, c, 1])
      + self.b_t.val().reshape([1, c, 1]);
    let over_feat =
      standardise(x, 1) * self.g_f.val().reshape([1, 1, t]) + self.b_f.val().reshape([1, 1, t]);
    let m = self.mix.val();
    over_time * m.clone().narrow(0, 0, 1).reshape([1, 1, 1])
      + over_feat * m.narrow(0, 1, 1).reshape([1, 1, 1])
  }
}

#[derive(Module, Debug)]
pub struct SwigluBlock {
  norm: LayerNorm,
  w1: Linear,
  w3: Linear,
  w2: Linear,
}

impl SwigluBlock {
  pub fn new(d: usize, ff_mult: usize, dev: &Device) -> Self {
    let m = ff_mult * d;
    Self {
      norm: LayerNormConfig::new(d).init(dev),
      w1: LinearConfig::new(d, m).init(dev),
      w3: LinearConfig::new(d, m).init(dev),
      w2: LinearConfig::new(m, d).init(dev),
    }
  }

  /// x: [batch, time, d]
  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    let y = self.norm.forward(x.clone());
    x + self
      .w2
      .forward(silu(self.w1.forward(y.clone())) * self.w3.forward(y))
  }
}
