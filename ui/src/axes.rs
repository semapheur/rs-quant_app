use wasm_bindgen::JsCast;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement};

use crate::renderer::{device_pixel_ratio, device_size, View};

/// Space reserved for the axes in CSS pixels. The GPU canvas covers everything else
pub const GUTTER_RIGHT: f64 = 64.0;
pub const GUTTER_BOTTOM: f64 = 24.0;

const BG: &str = "#12141a";
const GRID: &str = "rgba(255,255,255,0.06)";
const AXIS: &str = "#3a404c";
const TEXT: &str = "#9aa4b2";

const TIME_STEPS: &[f64] = &[
  0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0, 3600.0,
  7200.0, 14400.0, 21600.0, 43200.0, 86400.0,
];

pub struct Axes {
  canvas: HtmlCanvasElement,
  context: CanvasRenderingContext2d,
  last_key: Option<[f64; 10]>, // skip redraws when nothing changed
}

fn nice_step(raw: f64) -> f64 {
  let raw = raw.max(1e-9);
  let mag = 10f64.powf(raw.log10().floor());
  [1.0, 2.0, 5.0, 10.0]
    .iter()
    .map(|m| m * mag)
    .find(|s| *s >= raw)
    .unwrap_or(10.0 * mag)
}

fn time_step(raw: f64) -> f64 {
  TIME_STEPS
    .iter()
    .copied()
    .find(|s| *s >= raw)
    .unwrap_or(86_400.0)
}

/// Mutliples of step inside [lo, hi]
fn ticks(lo: f64, hi: f64, step: f64) -> impl Iterator<Item = f64> {
  let k0 = (lo / step).ceil() as i64;
  (k0..)
    .map(move |k| k as f64 * step)
    .take_while(move |v| *v <= hi)
    .take(256)
}

/// Pixel-align a line of "lw" device pixel so it renders crips
fn snap(v: f64, lw: f64) -> f64 {
  if (lw as i64) % 2 == 1 {
    v.floor() + 0.05
  } else {
    v.round()
  }
}

fn format_time(t: f64, step: f64) -> String {
  if step < 1.0 {
    return format!("{t:.1}s");
  }
  let s = t.round() as i64;
  if s >= 3600 {
    format!("{}:{:02}{:02}", s / 3600, s % 3600 / 60, s % 60)
  } else if s >= 60 {
    format!("{}:{:02}", s / 60, s % 60)
  } else {
    format!("{s}s")
  }
}

impl Axes {
  pub fn new(canvas: HtmlCanvasElement) -> Result<Self, String> {
    let context = canvas
      .get_context("2d")
      .map_err(|e| format!("{e:?}"))?
      .ok_or("no 2d context")?
      .dyn_into::<CanvasRenderingContext2d>()
      .map_err(|_| "not a 2d context".to_string())?;

    let (w, h) = device_size(&canvas);
    canvas.set_width(w);
    canvas.set_height(h);
    Ok(Self {
      canvas,
      context,
      last_key: None,
    })
  }

  /// Match the backing store to the on-screen size. Setting the size clears the canvas.
  pub fn fit(&mut self) {
    let (w, h) = device_size(&self.canvas);
    if self.canvas.width() != w || self.canvas.height() != h {
      self.canvas.set_width(w);
      self.canvas.set_height(h);
      self.last_key = None;
    }
  }

  /// `plot` is the GPU canvas size in device px; its top-left is this canvas' origin.
  pub fn draw(&mut self, v: &View, plot: (u32, u32), interval_us: u64, origin: u64) {
    let (w, h) = (self.canvas.width() as f64, self.canvas.height() as f64);
    let (pw, ph) = (plot.0 as f64, plot.1 as f64);
    let key = [
      v.x_min,
      v.x_max,
      v.y_min,
      v.y_max,
      pw,
      ph,
      w,
      h,
      interval_us as f64,
      origin as f64,
    ];
    if self.last_key == Some(key) {
      return;
    }
    self.last_key = Some(key);

    let context = &self.context;
    context.set_fill_style_str(BG);
    context.fill_rect(0.0, 0.0, w, h);
    if !(v.x_max > v.x_min && v.y_max > v.y_min && interval_us > 0 && pw > 0.0 && ph > 0.0) {
      return;
    }

    let dpr = device_pixel_ratio();
    let lw = dpr.floor().max(1.0);
    let font_size = (11.0 * dpr).round();
    let (tick, pad) = ((4.0 * dpr).round(), (8.0 * dpr).round());

    // price ticks as (value, y in device px)
    let y_step = nice_step((v.y_max - v.y_min) / (ph / (56.0 * dpr)).max(2.0)).max(1.0);
    let ys: Vec<(f64, f64)> = ticks(v.y_min, v.y_max, y_step)
      .map(|p| (p, (1.0 - (p - v.y_min) / (v.y_max - v.y_min)) * ph))
      .collect();

    // time ticks as (seconds, x in device px)
    let iv = interval_us as f64;
    let to_s = |x: f64| (x + origin as f64) * iv / 1e6;
    let (t0, t1) = (to_s(v.x_min), to_s(v.x_max));
    let t_step = time_step((t1 - t0) / (pw / (110.0 * dpr)).max(2.0));
    let xs: Vec<(f64, f64)> = ticks(t0, t1, t_step)
      .map(|t| {
        (
          t,
          (t * 1e6 / iv - origin as f64 - v.x_min) / (v.x_max - v.x_min) * pw,
        )
      })
      .collect();

    // grid
    context.set_stroke_style_str(GRID);
    context.set_line_width(lw);
    context.begin_path();
    for &(_, y) in &ys {
      let y = snap(y, lw);
      context.move_to(0.0, y);
      context.line_to(pw, y);
    }
    for &(_, x) in &xs {
      let x = snap(x, lw);
      context.move_to(x, 0.0);
      context.line_to(x, ph);
    }
    context.stroke();

    // axis lines (just outside the plot) and tick marks
    let (ax, ay) = (snap(pw, lw), snap(ph, lw));
    context.set_stroke_style_str(AXIS);
    context.begin_path();
    context.move_to(ax, 0.0);
    context.line_to(ax, h);
    context.move_to(0.0, ay);
    context.line_to(w, ay);
    for &(_, y) in &ys {
      let y = snap(y, lw);
      context.move_to(ax, y);
      context.line_to(ax + tick, y);
    }
    for &(_, x) in &xs {
      let x = snap(x, lw);
      context.move_to(x, ay);
      context.line_to(x, ay + tick);
    }
    context.stroke();

    // labels
    context.set_fill_style_str(TEXT);
    context.set_font(&format!("{font_size}px ui-monospace"));

    context.set_text_align("left");
    context.set_text_baseline("middle");
    for &(p, y) in &ys {
      if y < font_size * 0.5 || y > ph - font_size * 0.5 {
        continue; // would be clipped by the plot edge
      }
      let _ = context.fill_text(&format!("{}", p.round() as i64), ax + pad, y.round());
    }

    context.set_text_align("center");
    context.set_text_baseline("top");
    for &(t, x) in &xs {
      let text = format_time(t, t_step);
      let half = text.len() as f64 * font_size * 0.3; // monospace ~0.6em per char
      if x - half < 0.0 || x + half > w {
        continue;
      }
      let _ = context.fill_text(&text, x.round(), ay + tick + (3.0 * dpr).round());
    }
  }
}
