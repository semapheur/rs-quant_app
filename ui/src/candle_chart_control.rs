use lob_proto::{aggregate, upsert, Candle};
use std::{cell::RefCell, rc::Rc};

use crate::renderer::{Instance, Renderer, View};

/// Shared between the Dioxus component and the WebSocket loop. `None` until wgpu has initialised.
pub type ChartCell = Rc<RefCell<Option<ChartControl>>>;

pub struct AxisLabel {
  pub pct: f64, // 0..100 along the axis
  pub text: String,
}

pub async fn fetch_history() -> Option<Vec<Candle>> {
  let url = format!("{}/candles", crate::http_base());
  let response = gloo_net::http::Request::get(&url).send().await.ok()?;
  let bytes = response.binary().await.ok()?;
  postcard::from_bytes(&bytes).ok()
}

pub fn nice_ticks(lo: f64, hi: f64, target: usize) -> (Vec<f64>, f64) {
  if !(hi > lo) {
    return (vec![], 1.0);
  }

  let raw = ((hi - lo) / target as f64).max(1e-9);
  let mag = 10f64.powf(raw.log10().floor());
  let step = [1.0, 2.0, 5.0, 10.0]
    .iter()
    .map(|m| m * mag)
    .find(|s| *s >= raw)
    .unwrap();
  let mut t = (lo / step).ceil() * step;
  let mut v = Vec::new();
  while t <= hi && v.len() < 64 {
    v.push(t);
    t += step;
  }
  (v, step)
}

fn decimals(step: f64) -> usize {
  if step >= 1.0 {
    0
  } else {
    (-step.log10()).ceil() as usize
  }
}

pub struct ChartControl {
  pub renderer: Renderer,
  base: Vec<Candle>,
  shown: Vec<Candle>,  // aggregated at interval_us
  inst: Vec<Instance>, // CPU mirror of the GPU buffer
  pub interval_us: u64,
  origin: u64, // slot index that map to x = 0
  pub view: View,
  pub follow: bool, // keep the newest candle in view
}

impl ChartControl {
  pub fn new(renderer: Renderer) -> Self {
    Self {
      renderer,
      base: vec![],
      shown: vec![],
      inst: vec![],
      interval_us: 1_000_000,
      origin: 0,
      view: View {
        x_min: -60.0,
        x_max: 5.0,
        y_min: 0.0,
        y_max: 1.0,
      },
      follow: true,
    }
  }

  pub fn css_width(&self) -> f64 {
    self.renderer.css_width()
  }

  fn instance(c: &Candle, iv: u64, origin: u64) -> Instance {
    Instance {
      x: ((c.t_us / iv) - origin) as f32,
      ohlc: [c.open as f32, c.high as f32, c.low as f32, c.close as f32],
    }
  }

  /// Live updates from a Snapshot: re-fold only the trail.
  pub fn apply_updates(&mut self, ups: &[Candle]) {
    let Some(first) = ups.first() else { return };
    for c in ups {
      upsert(&mut self.base, *c);
    }
    self.rebuild_from(first.t_us);
    self.redraw();
  }

  /// History from GET /candles; re-apply anything that arrived over the WS meanwhile.
  pub fn load_history(&mut self, history: Vec<Candle>) {
    let live = std::mem::take(&mut self.base);
    self.base = history;
    for c in live {
      upsert(&mut self.base, c);
    }
    self.rebuild_all();
    self.redraw();
  }

  /// Server restarted the simulation
  pub fn reset(&mut self) {
    self.base.clear();
    self.rebuild_all();
    self.follow = true;
    self.redraw();
  }

  pub fn set_interval(&mut self, new_us: u64) {
    if new_us == self.interval_us || new_us == 0 {
      return;
    }
    // keep the same TIME window on screen across the change
    let (old_iv, old_o) = (self.interval_us as f64, self.origin as f64);
    let t0 = (self.view.x_min + old_o) * old_iv;
    let t1 = (self.view.x_max + old_o) * old_iv;
    self.interval_us = new_us;
    self.rebuild_all();
    let (iv, o) = (new_us as f64, self.origin as f64);
    self.view.x_min = t0 / iv - o;
    self.view.x_max = t1 / iv - o;
    self.redraw();
  }

  fn rebuild_all(&mut self) {
    self.shown.clear();
    self.inst.clear();
    self.rebuild_from(0);
  }

  fn rebuild_from(&mut self, from_t_us: u64) {
    let iv = self.interval_us;
    let bucket = from_t_us / iv * iv;
    let keep = self.shown.partition_point(|c| c.t_us < bucket);
    let b0 = self.base.partition_point(|c| c.t_us < bucket);
    self.shown.truncate(keep);
    self.inst.truncate(keep);
    self.shown.extend(aggregate(&self.base[b0..], iv));
    if keep == 0 {
      self.origin = self.shown.first().map_or(0, |c| c.t_us / iv);
    }
    let o = self.origin;
    self
      .inst
      .extend(self.shown[keep..].iter().map(|c| Self::instance(c, iv, o)));
    self.renderer.sync(&self.inst, keep);
  }

  // view manipulation

  /// `anchor`: 0..1 across the canvas.
  pub fn zoom_x(&mut self, factor: f64, anchor: f64) {
    let w = self.view.x_max - self.view.x_min;
    let nw = (w * factor).clamp(5.0, 1.0e6);
    let focus = self.view.x_min + w * anchor;
    self.view.x_min = focus - nw * anchor;
    self.view.x_max = self.view.x_min + nw;
    self.follow = false;
  }

  pub fn pan_x(&mut self, dx_frac: f64) {
    let w = self.view.x_max - self.view.x_min;
    self.view.x_min += dx_frac * w;
    self.view.x_max += dx_frac * w;
    self.follow = false;
  }

  pub fn redraw(&mut self) {
    let w = self.view.x_max - self.view.x_min;
    if self.follow {
      if let Some(last) = self.inst.last() {
        self.view.x_max = last.x as f64 + 3.0;
        self.view.x_min = self.view.x_max - w;
      }
    }

    // visible instance range (x is sorted): one slot of margin on each side
    let lo = self
      .inst
      .partition_point(|i| (i.x as f64) < self.view.x_min - 1.0);
    let hi = self
      .inst
      .partition_point(|i| (i.x as f64) <= self.view.x_max + 1.0);

    // auto-fit Y to the visible candles
    if lo < hi {
      let (mut mn, mut mx) = (f32::MAX, f32::MIN);
      for i in &self.inst[lo..hi] {
        mn = mn.min(i.ohlc[2]);
        mx = mx.max(i.ohlc[1]);
      }
      let pad = ((mx - mn) * 0.05).max(1.0) as f64;
      self.view.y_min = mn as f64 - pad;
      self.view.y_max = mx as f64 + pad;
    }
    self.renderer.render(&self.view, lo..hi);
  }

  /// (price labels, time labels) for the DOM overlay.
  pub fn axis_labels(&self) -> (Vec<AxisLabel>, Vec<AxisLabel>) {
    let v = &self.view;
    let (ys, ystep) = nice_ticks(v.y_min, v.y_max, 6);
    let yd = decimals(ystep);
    let price = ys
      .iter()
      .map(|&p| AxisLabel {
        pct: (p - v.y_min) / (v.y_max - v.y_min) * 100.0,
        text: format!("{p:.yd$}"),
      })
      .collect();

    let to_s = |x: f64| (x + self.origin as f64) * self.interval_us as f64 / 1e6;
    let (t0, t1) = (to_s(v.x_min), to_s(v.x_max));
    let (ts, tstep) = nice_ticks(t0, t1, 6);
    let td = decimals(tstep);
    let time = ts
      .iter()
      .map(|&t| AxisLabel {
        pct: (t - t0) / (t1 - t0) * 100.0,
        text: format!("{t:.td$}s"),
      })
      .collect();
    (price, time)
  }
}
