use crate::renderer::{Instance, Quad, View};
use crate::text_atlas::Atlas;
use lob_proto::Candle;

pub const GUTTER_RIGHT: f64 = 64.0;
pub const GUTTER_BOTTOM: f64 = 24.0;

const TIP_BG: [f32; 4] = rgb(0x1a, 0x1e, 0x27, 0.96);

const fn rgb(r: u8, g: u8, b: u8, a: f32) -> [f32; 4] {
  [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a]
}
pub const BG: [f32; 4] = rgb(0x12, 0x14, 0x1a, 1.0);
const GRID: [f32; 4] = rgb(255, 255, 255, 0.06);
const AXIS: [f32; 4] = rgb(0x3a, 0x40, 0x4c, 1.0);
const TEXT: [f32; 4] = rgb(0x9a, 0xa4, 0xb2, 1.0);
const WHITE: [f32; 4] = rgb(255, 255, 255, 1.0);
const UP: [f32; 4] = rgb(46, 204, 113, 1.0);
const DOWN: [f32; 4] = rgb(232, 77, 61, 1.0);
const VOL_UP: [f32; 4] = rgb(46, 204, 113, 0.35);
const VOL_DOWN: [f32; 4] = rgb(232, 77, 61, 0.35);
const DEPTH_BID: [f32; 4] = rgb(46, 204, 113, 0.22);
const DEPTH_ASK: [f32; 4] = rgb(232, 77, 61, 0.22);
const CROSS: [f32; 4] = rgb(255, 255, 255, 0.35);
const CROSS_TAG: [f32; 4] = rgb(0x4a, 0x52, 0x62, 1.0);

/// Fraction of the plot height the tallest volume bar may use, and of the width the deepest depth bar may use.
const VOL_FRAC: f64 = 0.20;
const DEPTH_FRAC: f64 = 0.18;

const TIME_STEPS: &[f64] = &[
  0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0, 3600.0,
  7200.0, 14400.0, 21600.0, 43200.0, 86400.0,
];

/// Order book depth. Levels are stored as (price, cumulative size from the touch outwards).
pub struct Depth {
  bids: Vec<(f32, f32)>,
  asks: Vec<(f32, f32)>,
}

fn accumulate(v: &mut [(f32, f32)]) {
  let mut sum = 0.0;
  for l in v.iter_mut() {
    sum += l.1;
    l.1 = sum;
  }
}

impl Depth {
  /// `bids` / `asks`: (price in ticks, size at that level), any order.
  pub fn new(mut bids: Vec<(f32, f32)>, mut asks: Vec<(f32, f32)>) -> Self {
    bids.sort_by(|a, b| b.0.total_cmp(&a.0)); // best bid first
    asks.sort_by(|a, b| a.0.total_cmp(&b.0)); // best ask first
    accumulate(&mut bids);
    accumulate(&mut asks);
    Self { bids, asks }
  }
}

/// Everything beyond grid + axes that one frame needs.
pub struct Extras<'a> {
  pub vis: &'a [Instance],       // visible candles
  pub vols: &'a [f32],           // same range as `vis`
  pub last: Option<(f32, bool)>, // (last close, is_up) of the newest candle
  pub show_volume: bool,
  pub depth: Option<&'a Depth>,   // None = hidden
  pub cursor: Option<(f64, f64)>, // mouse in CSS px, relative to the canvas
  pub candles: &'a [Candle],      // same range as `vis`
  pub show_tooltip: bool,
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

fn ticks(lo: f64, hi: f64, step: f64) -> impl Iterator<Item = f64> {
  let k0 = (lo / step).ceil() as i64;
  (k0..)
    .map(move |k| k as f64 * step)
    .take_while(move |v| *v <= hi)
    .take(256)
}

fn format_time(t: f64, step: f64) -> String {
  if step < 1.0 {
    return format!("{t:.1}s");
  }
  let s = t.round() as i64;
  if s >= 3600 {
    format!("{}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
  } else if s >= 60 {
    format!("{}:{:02}", s / 60, s % 60)
  } else {
    format!("{s}s")
  }
}

struct Out<'a> {
  quads: Vec<Quad>,
  atlas: &'a Atlas,
}

impl Out<'_> {
  fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [f32; 4]) {
    self.quads.push(Quad {
      rect: [x, y, w, h],
      uv: self.atlas.white_uv(),
      color,
    });
  }

  /// (x, y) = top-left of the text, in device px
  fn text(&mut self, s: &str, x: f32, y: f32, color: [f32; 4]) {
    let a = self.atlas;
    for (i, ch) in s.chars().enumerate() {
      if let Some(uv) = a.glyph_uv(ch) {
        let gx = (x + i as f32 * a.advance - 1.0).round();
        self.quads.push(Quad {
          rect: [gx, y.round(), a.cell_w, a.cell_h],
          uv,
          color,
        });
      }
    }
  }

  fn dash_h(&mut self, y: f32, x0: f32, x1: f32, dash: f32, th: f32, color: [f32; 4]) {
    let mut x = x0;
    while x < x1 {
      self.rect(x, y, dash.min(x1 - x), th, color);
      x += dash * 2.0;
    }
  }

  fn dash_v(&mut self, x: f32, y0: f32, y1: f32, dash: f32, th: f32, color: [f32; 4]) {
    let mut y = y0;
    while y < y1 {
      self.rect(x, y, th, dash.min(y1 - y), color);
      y += dash * 2.0;
    }
  }

  /// Filled label in the right gutter, vertically centred on `cy`.
  fn tag_right(&mut self, s: &str, cy: f32, g: &Geo, bg: [f32; 4], fg: [f32; 4]) {
    let h = self.atlas.cell_h;
    let cy = cy.min(g.ch - h / 2.0).max(h / 2.0);
    let top = (cy - h / 2.0).round();
    self.rect(g.pw + g.lw, top, g.cw - g.pw - g.lw, h, bg);
    self.text(s, g.pw + g.pad, top, fg);
  }

  /// Filled label in the bottom gutter, horizontally centred on `cx`.
  fn tag_bottom(&mut self, s: &str, cx: f32, g: &Geo, bg: [f32; 4], fg: [f32; 4]) {
    let h = self.atlas.cell_h;
    let w = s.chars().count() as f32 * self.atlas.advance + 2.0 * g.pad;
    let x = (cx - w / 2.0).clamp(0.0, (g.cw - w).max(0.0)).round();
    let gutter = g.ch - g.ph - g.lw;
    let y = (g.ph + g.lw + ((gutter - h) / 2.0).max(0.0)).round();
    self.rect(x, y, w, h, bg);
    self.text(s, x + g.pad, y, fg);
  }
}

/// Device-pixel layout numbers shared by the helpers.
struct Geo {
  pw: f32,
  ph: f32,
  cw: f32,
  ch: f32,
  lw: f32,
  pad: f32,
}

fn tooltip(o: &mut Out<'_>, c: &Candle, cursor: (f32, f32), g: &Geo, dpr: f64) {
  let a = o.atlas;
  let chg = c.close as i64 - c.open as i64;
  let pct = if c.open > 0 {
    chg as f64 / c.open as f64 * 100.0
  } else {
    0.0
  };
  let chg_col = if chg >= 0 { UP } else { DOWN };
  let rows: [(&str, String, [f32; 4]); 6] = [
    ("Open", c.open.to_string(), WHITE),
    ("High", c.high.to_string(), WHITE),
    ("Low", c.low.to_string(), WHITE),
    ("Close", c.close.to_string(), WHITE),
    ("Change", format!("{:+} ({:+.2}%)", chg, pct), chg_col),
    ("Volume", c.volume.to_string(), WHITE),
  ];
  let label_cols = 7.0; // "Change" + one space
  let val_cols = rows.iter().map(|r| r.1.chars().count()).max().unwrap_or(0) as f32;
  let pad = g.pad;
  let vpad = (4.0 * dpr).round() as f32;
  let w = (label_cols + val_cols) * a.advance + 2.0 * pad;
  let h = rows.len() as f32 * a.cell_h + 2.0 * vpad;
  let gap = (14.0 * dpr).round() as f32;

  let mut x = cursor.0 + gap;
  if x + w > g.pw {
    x = cursor.0 - gap - w; // flip to the left of the cursor
  }
  let x = x.clamp(0.0, (g.pw - w).max(0.0)).round();
  let y = (cursor.1 - h / 2.0).clamp(0.0, (g.ph - h).max(0.0)).round();

  o.rect(x, y, w, h, AXIS); // 1px border
  o.rect(x + g.lw, y + g.lw, w - 2.0 * g.lw, h - 2.0 * g.lw, TIP_BG);
  for (i, (label, value, col)) in rows.iter().enumerate() {
    let ty = y + vpad + i as f32 * a.cell_h;
    o.text(label, x + pad, ty, TEXT);
    o.text(value, x + pad + label_cols * a.advance, ty, *col);
  }
}

/// Returns (quads drawn under the candles, quads drawn over them).
/// `plot` = candle area in device px (top-left = canvas origin), `canvas` = full surface.
pub fn build(
  v: &View,
  plot: (u32, u32),
  canvas: (u32, u32),
  interval_us: u64,
  origin: u64,
  atlas: &Atlas,
  dpr: f64,
  extras: &Extras,
) -> (Vec<Quad>, Vec<Quad>) {
  let (pw, ph) = (plot.0 as f64, plot.1 as f64);
  let mut under = Out {
    quads: vec![],
    atlas,
  };
  let mut over = Out {
    quads: vec![],
    atlas,
  };
  if !(v.x_max > v.x_min && v.y_max > v.y_min && interval_us > 0 && pw > 0.0 && ph > 0.0) {
    return (under.quads, over.quads);
  }

  let lw = dpr.floor().max(1.0) as f32;
  let tick = (4.0 * dpr).round() as f32;
  let dash = (4.0 * dpr).round().max(2.0) as f32;
  let g = Geo {
    pw: pw as f32,
    ph: ph as f32,
    cw: canvas.0 as f32,
    ch: canvas.1 as f32,
    lw,
    pad: (8.0 * dpr).round() as f32,
  };
  let (xr, yr) = (v.x_max - v.x_min, v.y_max - v.y_min);
  let y_of = |p: f64| (1.0 - (p - v.y_min) / yr) * ph;

  let y_step = nice_step(yr / (ph / (56.0 * dpr)).max(2.0)).max(1.0);
  let ys: Vec<(f64, f64)> = ticks(v.y_min, v.y_max, y_step)
    .map(|p| (p, y_of(p)))
    .collect();

  let iv = interval_us as f64;
  let to_s = |x: f64| (x + origin as f64) * iv / 1e6;
  let (t0, t1) = (to_s(v.x_min), to_s(v.x_max));
  let t_step = time_step((t1 - t0) / (pw / (110.0 * dpr)).max(2.0));
  let xs: Vec<(f64, f64)> = ticks(t0, t1, t_step)
    .map(|t| (t, (t * 1e6 / iv - origin as f64 - v.x_min) / xr * pw))
    .collect();

  // ---------- under the candles ----------
  for &(_, y) in &ys {
    under.rect(0.0, y.round() as f32, g.pw, lw, GRID);
  }
  for &(_, x) in &xs {
    under.rect(x.round() as f32, 0.0, lw, g.ph, GRID);
  }

  // volume bars along the bottom of the plot
  if extras.show_volume && !extras.vis.is_empty() {
    let slot_px = pw / xr;
    let body_w = (0.8 * slot_px).round().max(1.0);
    let mut bars: Vec<(f64, f32, bool)> = Vec::new(); // (centre x px, volume, up)
    for (inst, &vol) in extras.vis.iter().zip(extras.vols) {
      let px = (inst.x as f64 + 0.5 - v.x_min) / xr * pw;
      let up = inst.ohlc[3] >= inst.ohlc[0];
      if slot_px < 1.0 {
        // more candles than pixels: keep the tallest per pixel column
        if let Some(b) = bars.last_mut() {
          if b.0.floor() == px.floor() {
            if vol > b.1 {
              b.1 = vol;
              b.2 = up;
            }
            continue;
          }
        }
      }
      bars.push((px, vol, up));
    }
    let vmax = bars.iter().map(|b| b.1).fold(0.0_f32, f32::max);
    if vmax > 0.0 {
      for (px, vol, up) in bars {
        if vol <= 0.0 {
          continue;
        }
        let h = ((vol / vmax) as f64 * VOL_FRAC * ph).round().max(1.0);
        let left = (px - 0.5 * body_w).round();
        let col = if up { VOL_UP } else { VOL_DOWN };
        under.rect(left as f32, (ph - h) as f32, body_w as f32, h as f32, col);
      }
    }
  }

  // order book depth: cumulative size as horizontal bars growing leftwards from the plot's right edge
  if let Some(d) = extras.depth {
    let in_view = |l: &(f32, f32)| (l.0 as f64) > v.y_min - 1.0 && (l.0 as f64) < v.y_max + 1.0;
    let max = d
      .bids
      .iter()
      .chain(d.asks.iter())
      .filter(|l| in_view(l))
      .map(|l| l.1)
      .fold(0.0_f32, f32::max);
    if max > 0.0 {
      let max_len = DEPTH_FRAC * pw;
      for (side, col) in [(&d.bids, DEPTH_BID), (&d.asks, DEPTH_ASK)] {
        for l in side.iter().filter(|l| in_view(l)) {
          let len = ((l.1 / max) as f64 * max_len).round().max(1.0);
          let top = y_of(l.0 as f64 + 0.5).round().max(0.0);
          let bot = y_of(l.0 as f64 - 0.5).round().min(ph);
          if bot <= top {
            continue;
          }
          under.rect(
            (pw - len) as f32,
            top as f32,
            len as f32,
            (bot - top) as f32,
            col,
          );
        }
      }
    }
  }

  // ---------- over the candles ----------
  // axis lines + tick marks
  over.rect(g.pw, 0.0, lw, g.ch, AXIS);
  over.rect(0.0, g.ph, g.cw, lw, AXIS);
  for &(_, y) in &ys {
    over.rect(g.pw + lw, y.round() as f32, tick, lw, AXIS);
  }
  for &(_, x) in &xs {
    over.rect(x.round() as f32, g.ph + lw, lw, tick, AXIS);
  }

  // price labels
  let half_h = atlas.cell_h as f64 / 2.0;
  for &(p, y) in &ys {
    if y < half_h || y > ph - half_h {
      continue;
    }
    over.text(
      &format!("{}", p.round() as i64),
      g.pw + g.pad,
      y as f32 - atlas.cell_h / 2.0,
      TEXT,
    );
  }

  // time labels
  for &(t, x) in &xs {
    let text = format_time(t, t_step);
    let half = text.len() as f32 * atlas.advance / 2.0;
    let x = x as f32;
    if x - half < 0.0 || x + half > g.cw {
      continue;
    }
    over.text(
      &text,
      x - half,
      g.ph + tick + (3.0 * dpr).round() as f32,
      TEXT,
    );
  }

  // last-price line + tag
  if let Some((close, up)) = extras.last {
    let col = if up { UP } else { DOWN };
    let y = y_of(close as f64);
    if (0.0..=ph).contains(&y) {
      over.dash_h(
        y.round() as f32,
        0.0,
        g.pw,
        dash,
        lw,
        [col[0], col[1], col[2], 0.7],
      );
    }
    over.tag_right(
      &format!("{}", close.round() as i64),
      y as f32,
      &g,
      col,
      WHITE,
    );
  }

  // crosshair + highlighted gutter labels
  if let Some((mx, my)) = extras.cursor {
    let (cx, cy) = (mx * dpr, my * dpr);
    if cx >= 0.0 && cx < pw && cy >= 0.0 && cy < ph {
      let slot = (v.x_min + cx / pw * xr).floor(); // snap x to the candle under the mouse
      let sx = ((slot + 0.5 - v.x_min) / xr * pw).round();
      let price = v.y_min + (1.0 - cy / ph) * yr;
      over.dash_h(cy.round() as f32, 0.0, g.pw, dash, lw, CROSS);
      over.dash_v(sx as f32, 0.0, g.ph, dash, lw, CROSS);
      over.tag_right(
        &format!("{}", price.round() as i64),
        cy as f32,
        &g,
        CROSS_TAG,
        WHITE,
      );
      let t = (slot + origin as f64) * iv / 1e6;
      over.tag_bottom(&format_time(t, iv / 1e6), sx as f32, &g, CROSS_TAG, WHITE);

      if extras.show_tooltip {
        let i = extras.vis.partition_point(|c| (c.x as f64) < slot);
        if let (Some(inst), Some(c)) = (extras.vis.get(i), extras.candles.get(i)) {
          if inst.x as f64 == slot {
            let m = (6.0 * dpr).round();
            let (top, bot) = (y_of(c.high as f64) - m, y_of(c.low as f64) + m);
            if cy >= top && cy <= bot {
              tooltip(&mut over, c, (cx as f32, cy as f32), &g, dpr);
            }
          }
        }
      }
    }
  }

  (under.quads, over.quads)
}
