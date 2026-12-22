//! Building blocks selected by `arch::LayerSpec`. Burn 0.22 style: no backend generic.
//! Blocks take [batch, channels, time] (what Conv1d uses) and return the same shape;
//! attention and Mamba move to [batch, time, channels] internally.

use crate::feature::{BinBlock, FeatureBlock, SwigluBlock};
use crate::model::f32_tensor;
use crate::ssd::{SsdBlock, SsdState};
use burn::{
  module::{Module, Param},
  nn::{
    conv::{Conv1d, Conv1dConfig},
    LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
  },
  tensor::{
    activation::{gelu, relu, silu, softmax, softplus},
    Device, Tensor,
  },
};

#[derive(Module, Debug)]
pub enum Block {
  Conv(ConvBlock),
  Attn(AttnBlock),
  Mamba(MambaBlock),
  /// Mamba-2 / Mamba-3 (dual form)
  Ssd(SsdBlock),
  Feature(FeatureBlock),
  Bin(BinBlock),
  Swiglu(SwigluBlock),
}

pub enum BlockState {
  Ssd(SsdState),
  Stateless,
}

impl Block {
  pub fn init_state(&self, b: usize, dev: &Device) -> BlockState {
    match self {
      Self::Ssd(s) => BlockState::Ssd(s.init_state(b, dev)),
      _ => BlockState::Stateless,
    }
  }

  /// One step on [batch, 1, d] (note: NOT the channels-first layout of `forward`).
  pub fn step(&self, x: Tensor<3>, st: &mut BlockState) -> Tensor<3> {
    match (self, st) {
      (Self::Ssd(s), BlockState::Ssd(st)) => s.step(x, st),
      (Self::Swiglu(s), _) => s.forward(x),
      _ => unreachable!("event models only hold causal SSD and SwiGLU blocks"),
    }
  }

  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    match self {
      Self::Conv(b) => b.forward(x),
      Self::Attn(b) => b.forward(x.swap_dims(1, 2)).swap_dims(1, 2),
      Self::Mamba(b) => b.forward(x.swap_dims(1, 2)).swap_dims(1, 2),
      Self::Ssd(b) => b.forward(x.swap_dims(1, 2)).swap_dims(1, 2),
      Self::Swiglu(b) => b.forward(x.swap_dims(1, 2)).swap_dims(1, 2),
      Self::Feature(b) => b.forward(x),
      Self::Bin(b) => b.forward(x),
    }
  }
}

// ---------------------------------------------------------------- conv

#[derive(Module, Debug)]
pub struct ConvBlock {
  conv: Conv1d,
}

impl ConvBlock {
  pub fn new(c: usize, kernel: usize, device: &Device) -> Self {
    Self {
      conv: Conv1dConfig::new(c, c, kernel)
        .with_padding(PaddingConfig1d::Same)
        .init(device),
    }
  }
  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    relu(self.conv.forward(x))
  }
}

// ---------------------------------------------------------------- attention

#[derive(Module, Debug)]
pub struct AttnBlock {
  n1: LayerNorm,
  qkv: Linear,
  out: Linear,
  n2: LayerNorm,
  ff1: Linear,
  ff2: Linear,
  heads: usize,
}

impl AttnBlock {
  pub fn new(d: usize, heads: usize, ff_mult: usize, device: &Device) -> Self {
    Self {
      n1: LayerNormConfig::new(d).init(device),
      qkv: LinearConfig::new(d, 3 * d).init(device),
      out: LinearConfig::new(d, d).init(device),
      n2: LayerNormConfig::new(d).init(device),
      ff1: LinearConfig::new(d, ff_mult * d).init(device),
      ff2: LinearConfig::new(ff_mult * d, d).init(device),
      heads,
    }
  }

  /// x: [batch, time, d]. Full (non-causal) attention: masked steps are marked by the mask channel.
  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    let [b, t, d] = x.dims();
    let (h, dh) = (self.heads, d / self.heads);
    let qkv = self.qkv.forward(self.n1.forward(x.clone()));
    let split = |i: usize| {
      qkv
        .clone()
        .narrow(2, i * d, d)
        .reshape([b, t, h, dh])
        .swap_dims(1, 2)
    };
    let (q, k, v) = (split(0), split(1), split(2)); // [b, h, t, dh]
    let att = softmax(
      q.matmul(k.swap_dims(2, 3)).div_scalar((dh as f32).sqrt()),
      3,
    );
    let o = att.matmul(v).swap_dims(1, 2).reshape([b, t, d]);
    let x = x + self.out.forward(o);
    let f = self
      .ff2
      .forward(gelu(self.ff1.forward(self.n2.forward(x.clone()))));
    x + f
  }
}

/// Sinusoidal positions, [1, d, time], added once before the first block when attention is used.
pub fn positions(d: usize, t: usize, device: &Device) -> Tensor<3> {
  let mut v = vec![0f32; d * t];
  for c in 0..d {
    let freq = (-((2 * (c / 2)) as f32) / d as f32 * 10_000f32.ln()).exp();
    for s in 0..t {
      let a = s as f32 * freq;
      v[c * t + s] = if c % 2 == 0 { a.sin() } else { a.cos() };
    }
  }
  f32_tensor(v, [1, d, t], device)
}

// ---------------------------------------------------------------- mamba

/// One direction of a selective SSM (S6): in-projection, causal depthwise conv, input-dependent
/// (dt, B, C), a sequential scan over time, gating and out-projection. The scan is a plain loop
/// of tensor ops: autodiff works with no custom kernel, and windows are short (50 steps by
/// default). For long windows this is the part to replace with a fused scan.
#[derive(Module, Debug)]
pub struct Mixer {
  in_proj: Linear,
  conv: Conv1d,
  x_proj: Linear,
  dt_proj: Linear,
  a_log: Param<Tensor<2>>,
  d_skip: Param<Tensor<1>>,
  out_proj: Linear,
  inner: usize,
  state: usize,
  dt_rank: usize,
  d_conv: usize,
}

impl Mixer {
  pub fn new(d: usize, d_state: usize, expand: usize, d_conv: usize, device: &Device) -> Self {
    let inner = expand * d;
    let dt_rank = d.div_ceil(16).max(1);
    // A = -(1..=N) per channel, stored as log so that it stays negative
    let a: Vec<f32> = (0..inner)
      .flat_map(|_| (1..=d_state).map(|j| (j as f32).ln()))
      .collect();
    // log-spaced Δ in [1e-3, 1e-1], stored as its inverse softplus
    let dt_bias: Vec<f32> = (0..inner)
      .map(|i| {
        let frac = i as f32 / (inner.max(2) - 1) as f32;
        let dt = (1e-3f32.ln() + frac * 100f32.ln()).exp();
        dt + (-(-dt).exp_m1()).ln()
      })
      .collect();
    let mut dt_proj = LinearConfig::new(dt_rank, inner).init(device);
    dt_proj.bias = Some(Param::from_tensor(f32_tensor(dt_bias, [inner], device)));
    Self {
      in_proj: LinearConfig::new(d, 2 * inner).init(device),
      conv: Conv1dConfig::new(inner, inner, d_conv)
        .with_groups(inner)
        .with_padding(PaddingConfig1d::Explicit(d_conv - 1, 0))
        .init(device),
      x_proj: LinearConfig::new(inner, dt_rank + 2 * d_state)
        .with_bias(false)
        .init(device),
      dt_proj: dt_proj,
      a_log: Param::from_tensor(f32_tensor(a, [inner, d_state], device)),
      d_skip: Param::from_tensor(Tensor::ones([inner], device)),
      out_proj: LinearConfig::new(inner, d).with_bias(false).init(device),
      inner,
      state: d_state,
      dt_rank,
      d_conv,
    }
  }

  /// u: [batch, time, d] -> [batch, time, d]
  pub fn forward(&self, u: Tensor<3>) -> Tensor<3> {
    let [b, t, _] = u.dims();
    let (di, n, r) = (self.inner, self.state, self.dt_rank);
    let dev = u.device();
    let xz = self.in_proj.forward(u);
    let x = xz.clone().narrow(2, 0, di);
    let z = xz.narrow(2, di, di);
    // padding d_conv-1 on the left only keeps the conv causal and the length at t
    let _ = self.d_conv;
    let xc = silu(self.conv.forward(x.swap_dims(1, 2)).narrow(2, 0, t)).swap_dims(1, 2); // [b, t, di]
    let p = self.x_proj.forward(xc.clone());
    let dt = softplus(self.dt_proj.forward(p.clone().narrow(2, 0, r)), 1.0); // [b, t, di]
    let bm = p.clone().narrow(2, r, n); // [b, t, n]
    let cm = p.narrow(2, r + n, n);
    let a = self.a_log.val().exp().neg().reshape([1, di, n]);

    let mut h = Tensor::zeros([b, di, n], &dev);
    let mut ys = Vec::with_capacity(t);
    for i in 0..t {
      let dti = dt.clone().narrow(1, i, 1).swap_dims(1, 2); // [b, di, 1]
      let xi = xc.clone().narrow(1, i, 1).swap_dims(1, 2);
      let bi = bm.clone().narrow(1, i, 1); // [b, 1, n]
      let ci = cm.clone().narrow(1, i, 1);
      let da = (dti.clone() * a.clone()).exp(); // [b, di, n]
      h = da * h + dti * xi * bi;
      ys.push((h.clone() * ci).sum_dim(2)); // [b, di, 1]
    }
    let y = Tensor::cat(ys, 2).swap_dims(1, 2); // [b, t, di]
    let y = (y + xc * self.d_skip.val().reshape([1, 1, di])) * silu(z);
    self.out_proj.forward(y)
  }
}

#[derive(Module, Debug)]
pub struct MambaBlock {
  norm: LayerNorm,
  fwd: Mixer,
  bwd: Option<Mixer>,
}

impl MambaBlock {
  pub fn new(
    d: usize,
    d_state: usize,
    expand: usize,
    d_conv: usize,
    bidirectional: bool,
    device: &Device,
  ) -> Self {
    Self {
      norm: LayerNormConfig::new(d).init(device),
      fwd: Mixer::new(d, d_state, expand, d_conv, device),
      bwd: bidirectional.then(|| Mixer::new(d, d_state, expand, d_conv, device)),
    }
  }

  /// x: [batch, time, d]
  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    let y = self.norm.forward(x.clone());
    let mut o = self.fwd.forward(y.clone());
    if let Some(bwd) = &self.bwd {
      o = o + bwd.forward(y.flip([1])).flip([1]);
    }
    x + o
  }
}
