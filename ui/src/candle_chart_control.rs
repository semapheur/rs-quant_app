use lob_proto::{aggregate, upsert, Candle};
use std::{cell::RefCell, rc::Rc};

use crate::axes::{Depth, Extras};
use crate::renderer::{Instance, Renderer, View};
use crate::resize::ResizeHandle;

/// Shared between the Dioxus component and the WebSocket loop. `None` until wgpu has initialised.
pub type ChartCell = Rc<RefCell<Option<ChartControl>>>;

pub async fn fetch_history() -> Option<Vec<Candle>> {
  let url = format!("{}/candles", crate::http_base());
  let response = gloo_net::http::Request::get(&url).send().await.ok()?;
  let bytes = response.binary().await.ok()?;
  postcard::from_bytes(&bytes).ok()
}

pub struct ChartControl {
  renderer: Renderer,
  _resize: Option<ResizeHandle>,
  base: Vec<Candle>,
  shown: Vec<Candle>,  // aggregated at interval_us
  inst: Vec<Instance>, // CPU mirror of the GPU buffer
  pub interval_us: u64,
  origin: u64, // slot index that maps to x = 0
  pub view: View,
  vols: Vec<f32>, // parallel to `inst`
  depth: Option<Depth>,
  cursor: Option<(f64, f64)>, // CSS px relative to the canvas
  pub follow: bool,           // keep the newest candle in view
  pub show_volume: bool,
  pub show_depth: bool,
  pub show_tooltip: bool,
}

impl ChartControl {
  pub fn new(renderer: Renderer) -> Self {
    Self {
      renderer,
      _resize: None,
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
      vols: vec![],
      depth: None,
      cursor: None,
      follow: true,
      show_volume: true,
      show_depth: true,
      show_tooltip: true,
    }
  }

  /// Keeps the ResizeObserver alive as long as the chart.
  pub fn keep_alive(&mut self, h: ResizeHandle) {
    self._resize = Some(h);
  }

  /// CSS width of the plot area (canvas minus the right gutter).
  pub fn css_width(&self) -> f64 {
    self.renderer.css_width()
  }

  /// Called by the ResizeObserver: resync the canvas backing store, then repaint.
  pub fn resize(&mut self) {
    self.renderer.fit_to_canvas();
    self.redraw();
  }

  fn instance(c: &Candle, iv: u64, origin: u64) -> Instance {
    Instance {
      x: ((c.t_us / iv) - origin) as f32,
      ohlc: [c.open as f32, c.high as f32, c.low as f32, c.close as f32],
    }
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
    self.depth = None;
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
    self.vols.clear();
    self.rebuild_from(0);
  }

  fn rebuild_from(&mut self, from_t_us: u64) {
    let iv = self.interval_us;
    let bucket = from_t_us / iv * iv;
    let keep = self.shown.partition_point(|c| c.t_us < bucket);
    let b0 = self.base.partition_point(|c| c.t_us < bucket);
    self.shown.truncate(keep);
    self.inst.truncate(keep);
    self.vols.truncate(keep);
    self.shown.extend(aggregate(&self.base[b0..], iv));
    if keep == 0 {
      self.origin = self.shown.first().map_or(0, |c| c.t_us / iv);
    }
    let o = self.origin;
    self
      .inst
      .extend(self.shown[keep..].iter().map(|c| Self::instance(c, iv, o)));
    self
      .vols
      .extend(self.shown[keep..].iter().map(|c| c.volume as f32));
    self.renderer.sync(&self.inst, keep);
  }

  /// Mouse position in CSS px relative to the canvas, or None when it leaves.
  pub fn set_cursor(&mut self, p: Option<(f64, f64)>) {
    self.cursor = p;
    self.redraw();
  }

  /// One snapshot = candle updates + book depth, with a single redraw.
  pub fn apply_snapshot(&mut self, ups: &[Candle], bids: Vec<(f32, f32)>, asks: Vec<(f32, f32)>) {
    self.depth = Some(Depth::new(bids, asks));
    for c in ups {
      upsert(&mut self.base, *c);
    }
    if let Some(first) = ups.first() {
      self.rebuild_from(first.t_us);
    }
    self.redraw();
  }

  // view manipulation

  /// `anchor`: 0..1 across the plot area.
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

    let last = self
      .inst
      .last()
      .map(|i| (i.ohlc[3], i.ohlc[3] >= i.ohlc[0]));
    let extras = Extras {
      vis: &self.inst[lo..hi],
      vols: &self.vols[lo..hi],
      last,
      show_volume: self.show_volume,
      depth: if self.show_depth {
        self.depth.as_ref()
      } else {
        None
      },
      cursor: self.cursor,
      candles: &self.shown[lo..hi],
      show_tooltip: self.show_tooltip,
    };
    self
      .renderer
      .render(&self.view, lo..hi, self.interval_us, self.origin, &extras);
  }
}
