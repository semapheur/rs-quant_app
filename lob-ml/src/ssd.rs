//! Mamba-2 (SSD) and Mamba-3 as one mixer, computed in the DUAL form of state space duality:
//!
//!     Y = (L ⊙ C Bᵀ) X          (article_dao_gu_2024, eq. 2)
//!
//! For a window of T steps this is a few batched matmuls and no loop over time. It is exactly the
//! recurrence h_t = α_t h_{t-1} + β_t B_{t-1} x_{t-1} + γ_t B_t x_t, y_t = C_tᵀ h_t.
//!
//!   Mamba-2:  β = 0, γ_t = Δ_t                      (exponential-Euler)
//!   Mamba-3:  α_t = exp(Δ_t A_t), β_t = (1-λ_t) Δ_t α_t, γ_t = λ_t Δ_t   (exponential-trapezoidal;
//!             article_lahoti_2026, eq. 5-7). The mask is the decay matrix times a two-band matrix.
//!   complex state: data-dependent rotary embedding on B and C (the "RoPE trick", Prop. 3-4):
//!             angle_t = sum_{s<=t} Δ_s θ_s per complex pair.
//!   MIMO rank R: B, C get R columns and X gets R copies; Y_i = sum_j (L ⊙ C_i B_jᵀ) X_j
//!             (eq. 12-14); x, gate and output use the data-independent rank scalings of App. C.
//!
//! Cost: the scan is CHUNKED (article_dao_gu_2024, section 6). The window is cut into chunks of
//! `chunk` steps; inside a chunk the quadratic form above is used, and a small state [N, P] per
//! head is carried between chunks with one matmul over the chunk axis. Compute and memory are
//! O(T * chunk) instead of O(T²), plus O(chunks²) for the state hand-over. `chunk = 0` turns
//! chunking off (one chunk = the plain quadratic form).
//! The trapezoid's third term is folded away before chunking: w_t = γ_t B_t x_t + β_t B_{t-1} x_{t-1}
//! is just two inputs per step (rank doubles), so the scan itself is a plain α-decay SSM.
//! Simplifications: B and C are shared by all heads (as in Mamba-2/3 MVA), the causal conv (when
//! on) acts on x only, and the rotation angle uses the mean of Δ over heads, since θ is shared.

use crate::model::f32_tensor;
use burn::{
  module::{Module, Param},
  nn::{
    conv::{Conv1d, Conv1dConfig},
    LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d, RmsNorm, RmsNormConfig,
  },
  tensor::{
    activation::{sigmoid, silu, softplus},
    Device, Tensor,
  },
};

#[derive(Clone, Copy, Debug)]
pub struct SsdOpts {
  pub heads: usize,
  pub d_state: usize,
  pub expand: usize,
  pub rank: usize,
  pub trap: bool,
  pub rope: bool,
  /// A_t from the input (Mamba-3) instead of a fixed per-head parameter (Mamba-2)
  pub data_a: bool,
  /// RMSNorm + learnable bias on B and C (Mamba-3)
  pub bc_norm: bool,
  /// causal depthwise conv kernel on x, if any
  pub conv: Option<usize>,
  /// RMSNorm after the gate (Mamba-2)
  pub gate_norm: bool,
  /// steps per chunk of the scan (0 = no chunking)
  pub chunk: usize,
}

impl SsdOpts {
  pub fn mamba2(heads: usize, d_state: usize, expand: usize, d_conv: usize, chunk: usize) -> Self {
    Self {
      heads,
      d_state,
      expand,
      rank: 1,
      trap: false,
      rope: false,
      data_a: false,
      bc_norm: false,
      conv: Some(d_conv),
      gate_norm: true,
      chunk,
    }
  }
  #[allow(clippy::too_many_arguments)]
  pub fn mamba3(
    heads: usize,
    d_state: usize,
    expand: usize,
    rank: usize,
    trap: bool,
    rope: bool,
    conv: Option<usize>,
    chunk: usize,
  ) -> Self {
    Self {
      heads,
      d_state,
      expand,
      rank,
      trap,
      rope,
      data_a: true,
      bc_norm: true,
      conv,
      gate_norm: false,
      chunk,
    }
  }
}

#[derive(Module, Debug)]
pub struct SsdMixer {
  in_proj: Linear,
  conv: Option<Conv1d>,
  dt_bias: Param<Tensor<1>>,
  a_log: Option<Param<Tensor<1>>>,
  d_skip: Param<Tensor<1>>,
  b_norm: Option<RmsNorm>,
  c_norm: Option<RmsNorm>,
  b_bias: Option<Param<Tensor<2>>>,
  c_bias: Option<Param<Tensor<2>>>,
  x_scale: Option<Param<Tensor<3>>>,
  z_scale: Option<Param<Tensor<3>>>,
  o_w: Option<Param<Tensor<3>>>,
  out_norm: Option<RmsNorm>,
  out_proj: Linear,
  inner: usize,
  heads: usize,
  state: usize,
  rank: usize,
  trap: bool,
  rope: bool,
  data_a: bool,
  chunk: usize,
}

/// Everything one direction needs to continue a sequence one step at a time.
pub struct SsdState {
  /// last k-1 inputs of the causal conv, [b, k-1, inner]
  hist: Option<Tensor<3>>,
  /// SSM state and the previous step's B⊗x (for the trapezoid rule), both [b, h, n, p]
  s: Tensor<4>,
  prev_v: Tensor<4>,
  /// accumulated rotation angle, [b, 1, n/2]
  angle: Option<Tensor<3>>,
}

impl SsdMixer {
  pub fn init_state(&self, b: usize, dev: &Device) -> SsdState {
    let (h, n, p) = (self.heads, self.state, self.inner / self.heads);
    let k = self.conv.as_ref().map_or(1, |c| c.weight.dims()[2]);
    SsdState {
      hist: (k > 1).then(|| Tensor::zeros([b, k - 1, self.inner], dev)),
      s: Tensor::zeros([b, h, n, p], dev),
      prev_v: Tensor::zeros([b, h, n, p], dev),
      angle: self.rope.then(|| Tensor::zeros([b, 1, n / 2], dev)),
    }
  }

  /// u: [batch, 1, d] -> [batch, 1, d]. Mirrors `forward` exactly.
  pub fn step(&self, u: Tensor<3>, st: &mut SsdState) -> Tensor<3> {
    let [b, _, _] = u.dims();
    let (di, h, n, r) = (self.inner, self.heads, self.state, self.rank);
    let p = di / h;

    let proj = self.in_proj.forward(u);
    let mut off = 0usize;
    let mut take = |k: usize| {
      let s = proj.clone().narrow(2, off, k);
      off += k;
      s
    };
    let z = take(di);
    let mut x = take(di);
    let braw = take(n * r);
    let craw = take(n * r);
    let dtraw = take(h);
    let araw = if self.data_a { Some(take(h)) } else { None };
    let lam = if self.trap {
      Some(sigmoid(take(h)))
    } else {
      None
    };
    let theta = if self.rope { Some(take(n / 2)) } else { None };

    if let Some(conv) = &self.conv {
      let win = match &st.hist {
        Some(hs) => Tensor::cat(vec![hs.clone(), x.clone()], 1),
        None => x.clone(),
      };
      let len = win.dims()[1];
      if len > 1 {
        st.hist = Some(win.clone().narrow(1, 1, len - 1));
      }
      let y = conv.forward(win.swap_dims(1, 2)).narrow(2, len - 1, 1);
      x = silu(y).swap_dims(1, 2);
    }

    let prep =
      |raw: Tensor<3>, norm: &Option<RmsNorm>, bias: &Option<Param<Tensor<2>>>| -> Tensor<4> {
        let mut v = raw.reshape([b, 1, r, n]);
        if let Some(nm) = norm {
          v = nm.forward(v);
        }
        if let Some(bi) = bias {
          v = v + bi.val().reshape([1, 1, r, n]);
        }
        v
      };
    let mut bm = prep(braw, &self.b_norm, &self.b_bias);
    let mut cm = prep(craw, &self.c_norm, &self.c_bias);

    let dt = softplus(dtraw + self.dt_bias.val().reshape([1, 1, h]), 1.0);
    let a = match &araw {
      Some(a) => softplus(a.clone(), 1.0).neg(),
      None => self
        .a_log
        .as_ref()
        .expect("a_log")
        .val()
        .exp()
        .neg()
        .reshape([1, 1, h]),
    };
    let la = dt.clone() * a;

    if let Some(th) = theta {
      let half = n / 2;
      let tau = std::f32::consts::TAU;
      let prev = st.angle.take().expect("angle");
      let ang = prev + dt.clone().mean_dim(2) * th;
      // only angle differences matter: wrap so f32 stays precise on long rollouts
      let ang = ang.clone() - ang.div_scalar(tau).floor().mul_scalar(tau);
      st.angle = Some(ang.clone());
      let c = ang.clone().cos().reshape([b, 1, 1, half]);
      let s = ang.sin().reshape([b, 1, 1, half]);
      let rot = |v: Tensor<4>| {
        let (v1, v2) = (v.clone().narrow(3, 0, half), v.narrow(3, half, half));
        Tensor::cat(
          vec![
            v1.clone() * c.clone() + v2.clone() * s.clone(),
            v2 * c.clone() - v1 * s.clone(),
          ],
          3,
        )
      };
      bm = rot(bm);
      cm = rot(cm);
    }

    let (gamma, beta) = match lam {
      Some(l) => {
        let g = l.clone() * dt.clone();
        let be = l.neg().add_scalar(1.0) * dt * la.clone().exp();
        (g, Some(be))
      }
      None => (dt, None),
    };

    // [b, 1, h, p] per-head view -> [b, h, r, p]
    let to4 = |v: Tensor<3>, scale: &Option<Param<Tensor<3>>>| -> Tensor<4> {
      let v = v.reshape([b, h, p, 1]);
      let v = match scale {
        Some(s) => v * s.val().reshape([1, h, p, r]),
        None => v,
      };
      v.swap_dims(2, 3)
    };
    let x4 = to4(x, &self.x_scale);
    let v = bm
      .reshape([b, r, n])
      .swap_dims(1, 2)
      .reshape([b, 1, n, r])
      .expand([b, h, n, r])
      .matmul(x4.clone()); // [b, h, n, p]

    let per_head = |t: Tensor<3>| t.reshape([b, h, 1, 1]);
    let mut s = st.s.clone() * per_head(la.exp()) + v.clone() * per_head(gamma);
    if let Some(be) = beta {
      s = s + st.prev_v.clone() * per_head(be);
    }
    st.s = s.clone();
    st.prev_v = v;

    let y = cm.reshape([b, 1, r, n]).expand([b, h, r, n]).matmul(s); // [b, h, r, p]
    let y = y + x4 * self.d_skip.val().reshape([1, h, 1, 1]);
    let y = y * silu(to4(z, &self.z_scale));
    let y = match &self.o_w {
      Some(w) => (y * w.val().reshape([1, h, r, p])).sum_dim(2),
      None => y,
    };
    let y = y.reshape([b, 1, di]);
    let y = match &self.out_norm {
      Some(nm) => nm.forward(y),
      None => y,
    };
    self.out_proj.forward(y)
  }
}

impl SsdBlock {
  pub fn init_state(&self, b: usize, dev: &Device) -> SsdState {
    assert!(
      self.bwd.is_none(),
      "a bidirectional block cannot run step by step"
    );
    self.fwd.init_state(b, dev)
  }

  /// x: [batch, 1, d]
  pub fn step(&self, x: Tensor<3>, st: &mut SsdState) -> Tensor<3> {
    let y = self.norm.forward(x.clone());
    x + self.fwd.step(y, st)
  }
}

/// [1, t, t] with 1 where step s <= t (row t, column s).
fn lower(t: usize, dev: &Device) -> Tensor<3> {
  let v: Vec<f32> = (0..t * t)
    .map(|i| if i % t <= i / t { 1.0 } else { 0.0 })
    .collect();
  f32_tensor(v, [1, t, t], dev)
}

/// Running sum over time of a [b, t, k] tensor, as one matmul with the lower-triangular ones.
fn cumsum_time(a: Tensor<3>, dev: &Device) -> Tensor<3> {
  let [b, t, _] = a.dims();
  lower(t, dev).expand([b, t, t]).matmul(a)
}

/// 1 where column < row, [1, 1, n, n].
fn strictly_lower(n: usize, dev: &Device) -> Tensor<4> {
  let v: Vec<f32> = (0..n * n)
    .map(|i| if i % n < i / n { 1.0 } else { 0.0 })
    .collect();
  f32_tensor(v, [1, 1, n, n], dev)
}

fn pad_time<const D: usize>(v: Tensor<D>, dim: usize, extra: usize, dev: &Device) -> Tensor<D> {
  if extra == 0 {
    return v;
  }
  let mut shape = v.dims();
  shape[dim] = extra;
  Tensor::cat(vec![v, Tensor::zeros(shape, dev)], dim)
}

/// The SSM scan.   h_t = α_t h_{t-1} + β_t v_{t-1} + γ_t v_t,   v_t = Σ_j B_j[t] ⊗ x_j[t],
///                 y_i[t] = C_i[t] · h_t,                      α_t = exp(la_t)
/// `la`, `gamma`, `beta` are [b, t, h] (`beta` None = Euler); `cm`, `bm` are [b, t, r, n];
/// `x5` is [b, h, t, r, p]. Returns [b, h, t, r, p]. `chunk` = steps per chunk (0 = one chunk).
#[allow(clippy::too_many_arguments)]
pub fn ssd_scan(
  la: Tensor<3>,
  gamma: Tensor<3>,
  beta: Option<Tensor<3>>,
  cm: Tensor<4>,
  bm: Tensor<4>,
  x5: Tensor<5>,
  chunk: usize,
  dev: &Device,
) -> Tensor<5> {
  let [b, t, h] = la.dims();
  let [_, _, r, n] = cm.dims();
  let p = x5.dims()[4];

  // fold γ and β into the inputs: the scan then only sees a decay and K = r or 2r inputs per step
  let xg = x5.clone() * gamma.swap_dims(1, 2).reshape([b, h, t, 1, 1]);
  let (bk, xk) = match beta {
    Some(be) => {
      let earlier = |v: Tensor<5>| -> Tensor<5> {
        if t > 1 {
          Tensor::cat(
            vec![Tensor::zeros([b, h, 1, r, p], dev), v.narrow(2, 0, t - 1)],
            2,
          )
        } else {
          Tensor::zeros([b, h, 1, r, p], dev)
        }
      };
      let xb = earlier(x5) * be.swap_dims(1, 2).reshape([b, h, t, 1, 1]);
      let b_prev = if t > 1 {
        Tensor::cat(
          vec![
            Tensor::zeros([b, 1, r, n], dev),
            bm.clone().narrow(1, 0, t - 1),
          ],
          1,
        )
      } else {
        Tensor::zeros([b, 1, r, n], dev)
      };
      (
        Tensor::cat(vec![bm, b_prev], 2),
        Tensor::cat(vec![xg, xb], 3),
      )
    }
    None => (bm, xg),
  };
  let k = bk.dims()[2];

  // cut into chunks of q steps (the tail is zero-padded: causal, so it cannot affect real steps)
  let q = if chunk == 0 { t } else { chunk.min(t) };
  let nc = t.div_ceil(q);
  let extra = nc * q - t;
  let b2 = b * nc;
  let la = pad_time(la, 1, extra, dev).reshape([b2, q, h]);
  let cm = pad_time(cm, 1, extra, dev).reshape([b2, q * r, n]);
  let bk = pad_time(bk, 1, extra, dev).reshape([b2, q * k, n]);
  let xk = pad_time(xk, 2, extra, dev)
    .reshape([b, h, nc, q, k, p])
    .swap_dims(1, 2)
    .reshape([b2, h, q * k, p]);

  // inside each chunk: Y = (L ⊙ C Bᵀ) X with L[t, s] = prod_{k=s+1..t} α_k
  let cs = cumsum_time(la, dev).swap_dims(1, 2); // [b2, h, q]
  let diff = cs.clone().reshape([b2, h, q, 1]) - cs.clone().reshape([b2, h, 1, q]);
  let l = diff.clamp_max(0.0).exp() * lower(q, dev).reshape([1, 1, q, q]);
  let g = cm
    .clone()
    .matmul(bk.clone().swap_dims(1, 2))
    .reshape([b2, 1, q, r, q, k]);
  let m = (l.reshape([b2, h, q, 1, q, 1]) * g).reshape([b2, h, q * r, q * k]);
  let mut y = m.matmul(xk.clone()); // [b2, h, q*r, p]

  if nc > 1 {
    // the state each chunk contributes: sum_s exp(cs_end - cs_s) B_k[s] ⊗ x_k[s]
    let cs_end = cs.clone().narrow(2, q - 1, 1); // [b2, h, 1]
    let to_end = (cs_end.clone() - cs.clone())
      .exp()
      .reshape([b2, h, q, 1, 1]);
    let xw = (xk.reshape([b2, h, q, k, p]) * to_end).reshape([b2, h, q * k, p]);
    let states = bk
      .swap_dims(1, 2)
      .reshape([b2, 1, n, q * k])
      .expand([b2, h, n, q * k])
      .matmul(xw); // [b2, h, n, p]

    // hand-over between chunks: H_in[c] = sum_{c' < c} exp(a_{c'+1} + .. + a_{c-1}) S_{c'}
    let a = cs_end.reshape([b, nc, h]); // log decay across each whole chunk
    let ca = cumsum_time(a.clone(), dev).swap_dims(1, 2); // [b, h, nc]
    let ca_prev = ca.clone() - a.swap_dims(1, 2);
    let dc = ca_prev.reshape([b, h, nc, 1]) - ca.reshape([b, h, 1, nc]);
    let hand = dc.clamp_max(0.0).exp() * strictly_lower(nc, dev);
    let flat = states.reshape([b, nc, h, n * p]).swap_dims(1, 2); // [b, h, nc, n*p]
    let h_in = hand.matmul(flat).swap_dims(1, 2).reshape([b2, h, n, p]);

    // each step also sees the carried-in state, decayed up to that step
    let carried = cm
      .reshape([b2, 1, q * r, n])
      .expand([b2, h, q * r, n])
      .matmul(h_in); // [b2, h, q*r, p]
    let carried = carried.reshape([b2, h, q, r, p]) * cs.exp().reshape([b2, h, q, 1, 1]);
    y = y + carried.reshape([b2, h, q * r, p]);
  }
  y.reshape([b, nc, h, q, r, p])
    .swap_dims(1, 2)
    .reshape([b, h, nc * q, r, p])
    .narrow(2, 0, t)
}

fn rms(n: usize, dev: &Device) -> RmsNorm {
  RmsNormConfig::new(n).init(dev)
}

impl SsdMixer {
  pub fn new(d: usize, o: SsdOpts, dev: &Device) -> Self {
    let (inner, h, n, r) = (o.expand * d, o.heads, o.d_state, o.rank);
    let p = inner / h;
    let proj_out = 2 * inner
      + 2 * n * r
      + h
      + if o.data_a { h } else { 0 }
      + if o.trap { h } else { 0 }
      + if o.rope { n / 2 } else { 0 };
    let frac = |i: usize| i as f32 / (h.max(2) - 1) as f32;
    // Δ starts log-uniform in [1e-3, 1e-1]; the bias is the inverse softplus of that
    let dt_bias: Vec<f32> = (0..h)
      .map(|i| {
        let dt = (1e-3f32.ln() + frac(i) * (1e-1f32.ln() - 1e-3f32.ln())).exp();
        dt + (-(-dt).exp_m1()).ln()
      })
      .collect();
    let a_log: Vec<f32> = (0..h).map(|i| (1.0 + 15.0 * frac(i)).ln()).collect();
    let ones2 = |a, b| Param::from_tensor(Tensor::<2>::ones([a, b], dev));
    let ones3 = |a, b, c| Param::from_tensor(Tensor::<3>::ones([a, b, c], dev));
    let mimo = r > 1;
    Self {
      in_proj: LinearConfig::new(d, proj_out).init(dev),
      conv: o.conv.map(|k| {
        Conv1dConfig::new(inner, inner, k)
          .with_groups(inner)
          .with_padding(PaddingConfig1d::Explicit(k - 1, 0))
          .init(dev)
      }),
      dt_bias: Param::from_tensor(f32_tensor(dt_bias, [h], dev)),
      a_log: (!o.data_a).then(|| Param::from_tensor(f32_tensor(a_log, [h], dev))),
      d_skip: Param::from_tensor(Tensor::ones([h], dev)),
      b_norm: o.bc_norm.then(|| rms(n, dev)),
      c_norm: o.bc_norm.then(|| rms(n, dev)),
      b_bias: o.bc_norm.then(|| ones2(r, n)),
      c_bias: o.bc_norm.then(|| ones2(r, n)),
      x_scale: mimo.then(|| ones3(h, p, r)),
      z_scale: mimo.then(|| ones3(h, p, r)),
      o_w: mimo.then(|| Param::from_tensor(Tensor::<3>::ones([h, r, p], dev).div_scalar(r as f32))),
      out_norm: o.gate_norm.then(|| rms(inner, dev)),
      out_proj: LinearConfig::new(inner, d).with_bias(false).init(dev),
      inner,
      heads: h,
      state: n,
      rank: r,
      trap: o.trap,
      rope: o.rope,
      data_a: o.data_a,
      chunk: o.chunk,
    }
  }

  /// u: [batch, time, d] -> [batch, time, d]
  pub fn forward(&self, u: Tensor<3>) -> Tensor<3> {
    let [b, t, _] = u.dims();
    let (di, h, n, r) = (self.inner, self.heads, self.state, self.rank);
    let p = di / h;
    let dev = u.device();

    let proj = self.in_proj.forward(u);
    let mut off = 0usize;
    let mut take = |k: usize| {
      let s = proj.clone().narrow(2, off, k);
      off += k;
      s
    };
    let z = take(di);
    let mut x = take(di);
    let braw = take(n * r);
    let craw = take(n * r);
    let dtraw = take(h);
    let araw = if self.data_a { Some(take(h)) } else { None };
    let lam = if self.trap {
      Some(sigmoid(take(h)))
    } else {
      None
    };
    let theta = if self.rope { Some(take(n / 2)) } else { None };

    if let Some(conv) = &self.conv {
      x = silu(conv.forward(x.swap_dims(1, 2)).narrow(2, 0, t)).swap_dims(1, 2);
    }

    let prep =
      |raw: Tensor<3>, norm: &Option<RmsNorm>, bias: &Option<Param<Tensor<2>>>| -> Tensor<4> {
        let mut v = raw.reshape([b, t, r, n]);
        if let Some(nm) = norm {
          v = nm.forward(v);
        }
        if let Some(bi) = bias {
          v = v + bi.val().reshape([1, 1, r, n]);
        }
        v
      };
    let mut bm = prep(braw, &self.b_norm, &self.b_bias);
    let mut cm = prep(craw, &self.c_norm, &self.c_bias);

    let dt = softplus(dtraw + self.dt_bias.val().reshape([1, 1, h]), 1.0); // [b, t, h]
    let a = match &araw {
      Some(a) => softplus(a.clone(), 1.0).neg(),
      None => self
        .a_log
        .as_ref()
        .expect("a_log")
        .val()
        .exp()
        .neg()
        .reshape([1, 1, h]),
    };
    let la = dt.clone() * a; // log α_t, <= 0

    if let Some(th) = theta {
      let half = n / 2;
      let ang = cumsum_time(dt.clone().mean_dim(2) * th, &dev); // [b, t, n/2]
      let c = ang.clone().cos().reshape([b, t, 1, half]);
      let s = ang.sin().reshape([b, t, 1, half]);
      let rot = |v: Tensor<4>| {
        let (v1, v2) = (v.clone().narrow(3, 0, half), v.narrow(3, half, half));
        Tensor::cat(
          vec![
            v1.clone() * c.clone() + v2.clone() * s.clone(),
            v2 * c.clone() - v1 * s.clone(),
          ],
          3,
        )
      };
      bm = rot(bm);
      cm = rot(cm);
    }

    let (gamma, beta) = match lam {
      Some(l) => {
        let g = l.clone() * dt.clone();
        let be = l.neg().add_scalar(1.0) * dt * la.clone().exp();
        (g, Some(be))
      }
      None => (dt, None),
    };
    let to5 = |v: Tensor<3>, scale: &Option<Param<Tensor<3>>>| -> Tensor<5> {
      let v = v.reshape([b, t, h, p, 1]);
      let v = match scale {
        Some(s) => v * s.val().reshape([1, 1, h, p, r]),
        None => v,
      };
      v.swap_dims(1, 2).swap_dims(3, 4) // [b, h, t, r, p]
    };
    let x5 = to5(x, &self.x_scale);
    let y = ssd_scan(la, gamma, beta, cm, bm, x5.clone(), self.chunk, &dev); // [b, h, t, r, p]
    let y = y + x5 * self.d_skip.val().reshape([1, h, 1, 1, 1]);
    let y = y * silu(to5(z, &self.z_scale));
    let y = match &self.o_w {
      Some(w) => (y * w.val().reshape([1, h, 1, r, p])).sum_dim(3),
      None => y,
    };
    let y = y.reshape([b, h, t, p]).swap_dims(1, 2).reshape([b, t, di]);
    let y = match &self.out_norm {
      Some(nm) => nm.forward(y),
      None => y,
    };
    self.out_proj.forward(y)
  }
}

#[derive(Module, Debug)]
pub struct SsdBlock {
  norm: LayerNorm,
  fwd: SsdMixer,
  bwd: Option<SsdMixer>,
}

impl SsdBlock {
  pub fn new(d: usize, o: SsdOpts, bidirectional: bool, dev: &Device) -> Self {
    Self {
      norm: LayerNormConfig::new(d).init(dev),
      fwd: SsdMixer::new(d, o, dev),
      bwd: bidirectional.then(|| SsdMixer::new(d, o, dev)),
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

#[cfg(test)]
mod tests {
  use super::*;
  use crate::model::to_vec;

  fn val(i: usize, salt: usize) -> f32 {
    (((i * 37 + salt * 101) % 211) as f32 / 211.0) - 0.5
  }

  /// Chunked and unchunked scans must both equal the step-by-step recurrence (trapezoid, MIMO,
  /// several heads), including a window that is not a multiple of the chunk size.
  #[test]
  fn scan_matches_the_recurrence_for_every_chunk_size() {
    let dev = Device::default();
    let (t, h, r, n, p) = (10usize, 2usize, 2usize, 4usize, 3usize);
    let la_v: Vec<f32> = (0..t * h).map(|i| -0.05 - 0.4 * val(i, 1).abs()).collect();
    let g_v: Vec<f32> = (0..t * h).map(|i| 0.2 + 0.5 * val(i, 2).abs()).collect();
    let be_v: Vec<f32> = (0..t * h).map(|i| 0.1 * val(i, 3).abs()).collect();
    let c_v: Vec<f32> = (0..t * r * n).map(|i| val(i, 4)).collect();
    let b_v: Vec<f32> = (0..t * r * n).map(|i| val(i, 5)).collect();
    let x_v: Vec<f32> = (0..h * t * r * p).map(|i| val(i, 6)).collect();

    // reference: the recurrence, one step at a time
    let mut want = vec![0f32; h * t * r * p];
    for hh in 0..h {
      let mut state = vec![0f32; n * p];
      let mut prev = vec![0f32; n * p];
      for tt in 0..t {
        let mut v = vec![0f32; n * p];
        for j in 0..r {
          for nn in 0..n {
            for pp in 0..p {
              v[nn * p + pp] += b_v[(tt * r + j) * n + nn] * x_v[((hh * t + tt) * r + j) * p + pp];
            }
          }
        }
        let (a, g, be) = (la_v[tt * h + hh].exp(), g_v[tt * h + hh], be_v[tt * h + hh]);
        for i in 0..n * p {
          state[i] = a * state[i] + be * prev[i] + g * v[i];
        }
        prev = v;
        for i in 0..r {
          for pp in 0..p {
            let s: f32 = (0..n)
              .map(|nn| c_v[(tt * r + i) * n + nn] * state[nn * p + pp])
              .sum();
            want[((hh * t + tt) * r + i) * p + pp] = s;
          }
        }
      }
    }

    for chunk in [0usize, 4, 3, 10] {
      let y = ssd_scan(
        f32_tensor(la_v.clone(), [1, t, h], &dev),
        f32_tensor(g_v.clone(), [1, t, h], &dev),
        Some(f32_tensor(be_v.clone(), [1, t, h], &dev)),
        f32_tensor(c_v.clone(), [1, t, r, n], &dev),
        f32_tensor(b_v.clone(), [1, t, r, n], &dev),
        f32_tensor(x_v.clone(), [1, h, t, r, p], &dev),
        chunk,
        &dev,
      );
      let got = to_vec(y);
      assert_eq!(got.len(), want.len());
      for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!(
          (a - b).abs() < 1e-4,
          "chunk {chunk}, element {i}: {a} vs {b}"
        );
      }
    }
  }

  #[test]
  fn stepping_matches_the_parallel_scan() {
    let dev = Device::default();
    let (t, d) = (11usize, 8usize);
    for o in [
      SsdOpts::mamba2(2, 4, 2, 4, 4),
      SsdOpts::mamba3(2, 4, 2, 2, true, true, Some(3), 4),
      SsdOpts::mamba3(2, 4, 2, 1, false, false, None, 0),
    ] {
      let blk = SsdBlock::new(d, o, false, &dev);
      let u = f32_tensor((0..t * d).map(|i| val(i, 8)).collect(), [1, t, d], &dev);
      let want = to_vec(blk.forward(u.clone()));
      let mut st = blk.init_state(1, &dev);
      for i in 0..t {
        let got = to_vec(blk.step(u.clone().narrow(1, i, 1), &mut st));
        for (a, b) in got.iter().zip(&want[i * d..(i + 1) * d]) {
          assert!((a - b).abs() < 1e-4, "{o:?} step {i}: {a} vs {b}");
        }
      }
    }
  }
}
