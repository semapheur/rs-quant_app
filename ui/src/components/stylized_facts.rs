use dioxus::prelude::*;
use lob_proto::stats::{self, Impact};
use lob_proto::{aggregate, parse_interval, upsert, Candle, ModelConfig, Snapshot, TradeMsg};
use std::f64::consts::PI;

const LAGS: usize = 25;
const MAX_RET: usize = 6000;
const MAX_TRADES: usize = 30_000;
const MAX_CANDLES: usize = 60_000; // 100 ms base candles: about 100 minutes of sim time
const SPREAD_MAX: usize = 20;
const DEPTH_LEVELS: usize = 20;
const HIST_BINS: usize = 49;
const HIST_RANGE: f64 = 6.0;
const MIN_RET: usize = 100;
const RECALC_EVERY: u64 = 10; // snapshots between recomputations

const MUTED: &str = "color:#9aa4b2;font-size:0.8em;";
const BLUE: &str = "#4c8bf5";
const AMBER: &str = "#e0a030";

// ---------------------------------------------------------------------------
// Accumulated data. Candles come straight from the snapshot; trades and book
// samples are not kept by the server, so we collect them as snapshots arrive.
// ---------------------------------------------------------------------------

struct Accum {
  epoch: u32,
  params: Option<ModelConfig>,
  last_sim_time: f64,
  last_calc_seq: Option<u64>,
  window_start_us: u64,
  last_trade_t: Option<u64>,
  trades: Vec<TradeMsg>,
  candles: Vec<Candle>, // base candles, upserted from each snapshot (they carry only recent ones)
  spread: [u64; SPREAD_MAX],
  depth: [f64; DEPTH_LEVELS],
  book_n: u64,
}

impl Accum {
  fn new() -> Self {
    Self {
      epoch: 0,
      params: None,
      last_sim_time: -1.0,
      last_calc_seq: None,
      window_start_us: 0,
      last_trade_t: None,
      trades: Vec::new(),
      candles: Vec::new(),
      spread: [0; SPREAD_MAX],
      depth: [0.0; DEPTH_LEVELS],
      book_n: 0,
    }
  }

  /// Forget everything collected so far; only data after `start_us` counts.
  fn clear(&mut self, start_us: u64) {
    self.window_start_us = start_us;
    self.last_trade_t = None;
    self.trades.clear();
    self.candles.clear();
    self.spread = [0; SPREAD_MAX];
    self.depth = [0.0; DEPTH_LEVELS];
    self.book_n = 0;
    self.last_calc_seq = None;
  }
}

#[derive(Clone, Default)]
struct Facts {
  n_returns: usize,
  n_orders: usize,
  n_book: u64,
  band: f64,
  flow_band: f64,
  ret_acf: Vec<f64>,
  abs_acf: Vec<f64>,
  flow_acf: Vec<f64>,
  kurt: Option<f64>,
  std: Option<f64>,
  tail: Vec<f64>,
  spread: Vec<f64>,
  mean_spread: f64,
  depth: Vec<f64>,
  impact: Impact,
}

fn band(n: usize) -> f64 {
  if n > 0 {
    1.96 / (n as f64).sqrt()
  } else {
    0.0
  }
}

fn interval_us(s: &str) -> u64 {
  parse_interval(s).unwrap_or(1_000_000)
}

fn compute(a: &Accum, interval_us: u64) -> Facts {
  let agg = aggregate(&a.candles, interval_us);
  let mut closes = stats::dense_closes(&agg, interval_us);
  closes.pop(); // the last bucket is still forming
  if closes.len() > MAX_RET + 1 {
    let d = closes.len() - MAX_RET - 1;
    closes.drain(..d);
  }
  let rets = stats::diffs(&closes);
  let abs: Vec<f64> = rets.iter().map(|r| r.abs()).collect();
  let moments = stats::moments(&rets);

  let signs = stats::order_signs(&a.trades);

  let spread_total: u64 = a.spread.iter().sum();
  let spread: Vec<f64> = if spread_total > 0 {
    a.spread
      .iter()
      .map(|&c| c as f64 / spread_total as f64)
      .collect()
  } else {
    vec![]
  };
  let mean_spread: f64 = spread
    .iter()
    .enumerate()
    .map(|(i, p)| (i + 1) as f64 * p)
    .sum();
  let depth: Vec<f64> = if a.book_n > 0 {
    a.depth.iter().map(|d| d / a.book_n as f64).collect()
  } else {
    vec![]
  };

  Facts {
    n_returns: rets.len(),
    n_orders: signs.len(),
    n_book: a.book_n,
    band: band(rets.len()),
    flow_band: band(signs.len()),
    ret_acf: stats::acf(&rets, LAGS),
    abs_acf: stats::acf(&abs, LAGS),
    flow_acf: stats::acf(&signs, LAGS),
    kurt: moments.map(|m| m.excess_kurtosis),
    std: moments.map(|m| m.std),
    tail: moments
      .map(|m| stats::std_density(&rets, &m, HIST_RANGE, HIST_BINS))
      .unwrap_or_default(),
    spread,
    mean_spread,
    depth,
    impact: stats::impact(&a.trades, interval_us),
  }
}

// ---------------------------------------------------------------------------
// Verdicts: (Some(true) = reproduced, Some(false) = not reproduced, None = n/a)
// ---------------------------------------------------------------------------

type Verdict = (Option<bool>, String);

fn collecting() -> Verdict {
  (None, "Collecting data...".into())
}

fn judge_returns(f: &Facts) -> Verdict {
  if f.n_returns < MIN_RET || f.ret_acf.is_empty() {
    return collecting();
  }
  let out = f.ret_acf.iter().filter(|r| r.abs() > f.band).count();
  (
    Some(out <= f.ret_acf.len() / 6),
    format!(
      "{out} of {} lags outside the \u{b1}{:.2} band; lag 1 = {:+.2}",
      f.ret_acf.len(),
      f.band,
      f.ret_acf[0]
    ),
  )
}

fn judge_abs(f: &Facts) -> Verdict {
  if f.n_returns < MIN_RET || f.abs_acf.is_empty() {
    return collecting();
  }
  let head: Vec<f64> = f.abs_acf.iter().copied().take(5).collect();
  let m = stats::mean(&head);
  (
    Some(m > 2.0 * f.band),
    format!(
      "mean of lags 1-5 = {m:.2} (band \u{b1}{:.2}); lag {LAGS} = {:.2}",
      f.band,
      f.abs_acf[LAGS - 1]
    ),
  )
}

fn judge_tails(f: &Facts) -> Verdict {
  match (f.kurt, f.std) {
    (Some(k), Some(sd)) if f.n_returns >= MIN_RET => (
      Some(k > 1.0),
      format!("Excess kurtosis {k:.1} (normal = 0); return std {sd:.2} ticks"),
    ),
    _ => collecting(),
  }
}

fn judge_flow(f: &Facts) -> Verdict {
  if f.n_orders < 200 || f.flow_acf.len() < 10 {
    return collecting();
  }
  let (l1, l10) = (f.flow_acf[0], f.flow_acf[9]);
  let long = l1 > f.flow_band && l10 > f.flow_band;
  let text = if long {
    format!("lag 1 = {l1:.2}, lag 10 = {l10:.2}: persistence still visible after 10 orders")
  } else {
    format!("lag 1 = {l1:.2}, lag 10 = {l10:.2}: persistence dies out quickly (real flow stays positive for hundreds of orders)")
  };
  (Some(long), text)
}

fn judge_spread(f: &Facts) -> Verdict {
  if f.spread.is_empty() {
    return collecting();
  }
  let mode = f
    .spread
    .iter()
    .enumerate()
    .max_by(|a, b| a.1.total_cmp(b.1))
    .map(|(i, _)| i + 1)
    .unwrap_or(1);
  (
    None,
    format!(
      "Mean spread {:.1} ticks, most common {mode} tick(s)",
      f.mean_spread
    ),
  )
}

fn judge_depth(f: &Facts) -> Verdict {
  if f.depth.is_empty() {
    return collecting();
  }
  let peak = f
    .depth
    .iter()
    .enumerate()
    .max_by(|a, b| a.1.total_cmp(b.1))
    .map(|(i, _)| i)
    .unwrap_or(0);
  (
    None,
    format!(
      "Deepest {peak} ticks from the touch ({:.0} at the touch)",
      f.depth[0]
    ),
  )
}

fn judge_impact(f: &Facts) -> Verdict {
  match f.impact.fit {
    Some((slope, _)) => (
      Some((0.3..=0.7).contains(&slope)),
      format!("Impact grows as volume^{slope:.2} (square-root law: about 0.5)"),
    ),
    None => (None, "Not enough trades yet for a fit".into()),
  }
}

// ---------------------------------------------------------------------------
// Charts (plain SVG)
// ---------------------------------------------------------------------------

#[component]
fn Empty() -> Element {
  rsx! { div { style: "{MUTED}padding:1.5rem 0;text-align:center;", "Collecting data..." } }
}

/// Bar chart; optional dashed plus/minus band lines (95% confidence for autocorrelations).
#[component]
fn Bars(
  values: Vec<f64>,
  band: Option<f64>,
  x0: String,
  x1: String,
  color: &'static str,
) -> Element {
  if values.is_empty() {
    return rsx! { Empty {} };
  }
  let (w, h, top, bot, left) = (240.0_f64, 84.0_f64, 4.0_f64, 14.0_f64, 4.0_f64);
  let b = band.unwrap_or(0.0);
  let mut lo = values.iter().copied().fold(0.0, f64::min).min(-b);
  let mut hi = values.iter().copied().fold(0.0, f64::max).max(b);
  if hi - lo < 1e-12 {
    hi = lo + 1e-12;
  }
  let pad = (hi - lo) * 0.08;
  hi += pad;
  if lo < 0.0 {
    lo -= pad;
  }
  let (pw, ph) = (w - left - 2.0, h - top - bot);
  let y = |v: f64| top + (hi - v) / (hi - lo) * ph;
  let slot = pw / values.len() as f64;
  let bw = slot * 0.7;
  let zero = y(0.0);
  let (yb_pos, yb_neg) = (y(b), y(-b));
  let bars: Vec<(f64, f64, f64)> = values
    .iter()
    .enumerate()
    .map(|(i, &v)| {
      let x = left + i as f64 * slot + (slot - bw) / 2.0;
      let (yt, yb) = if v >= 0.0 { (y(v), zero) } else { (zero, y(v)) };
      (x, yt, (yb - yt).max(0.5))
    })
    .collect();
  let label_y = h - 3.0;
  let right = w - 2.0;

  rsx! {
    svg { view_box: "0 0 {w} {h}", width: "100%", style: "display:block;",
      line { x1: "{left}", x2: "{right}", y1: "{zero:.1}", y2: "{zero:.1}", stroke: "#555", stroke_width: "0.5" }
      if band.is_some() {
        line { x1: "{left}", x2: "{right}", y1: "{yb_pos:.1}", y2: "{yb_pos:.1}", stroke: "{AMBER}", stroke_width: "0.6", stroke_dasharray: "3 2" }
        line { x1: "{left}", x2: "{right}", y1: "{yb_neg:.1}", y2: "{yb_neg:.1}", stroke: "{AMBER}", stroke_width: "0.6", stroke_dasharray: "3 2" }
      }
      for (i, (x, yt, bh)) in bars.iter().enumerate() {
        rect { key: "{i}", x: "{x:.1}", y: "{yt:.1}", width: "{bw:.1}", height: "{bh:.1}", fill: "{color}" }
      }
      text { x: "{left}", y: "{label_y}", font_size: "7", fill: "#9aa4b2", "{x0}" }
      text { x: "{right}", y: "{label_y}", font_size: "7", fill: "#9aa4b2", text_anchor: "end", "{x1}" }
    }
  }
}

/// Standardised-return density on a log axis, with the normal curve for comparison.
#[component]
fn TailPlot(density: Vec<f64>) -> Element {
  if density.iter().all(|d| *d <= 0.0) {
    return rsx! { Empty {} };
  }
  let (w, h, left, top, bot) = (240.0_f64, 100.0_f64, 24.0_f64, 4.0_f64, 12.0_f64);
  let (pw, ph) = (w - left - 4.0, h - top - bot);
  let x = |z: f64| left + (z + HIST_RANGE) / (2.0 * HIST_RANGE) * pw;
  let y = |d: f64| top + (-d.max(1e-4).log10()) / 4.0 * ph; // 1 at top, 1e-4 at bottom
  let bw = 2.0 * HIST_RANGE / density.len() as f64;
  let dots: Vec<(f64, f64)> = density
    .iter()
    .enumerate()
    .filter(|(_, d)| **d > 0.0)
    .map(|(i, d)| (x(-HIST_RANGE + (i as f64 + 0.5) * bw), y(*d)))
    .collect();
  let normal = (0..=60)
    .map(|k| {
      let z = -HIST_RANGE + k as f64 * (2.0 * HIST_RANGE / 60.0);
      (z, (-z * z / 2.0).exp() / (2.0 * PI).sqrt())
    })
    .filter(|(_, d)| *d >= 1e-4)
    .map(|(z, d)| format!("{:.1},{:.1}", x(z), y(d)))
    .collect::<Vec<_>>()
    .join(" ");
  let grid = [
    (y(0.1), y(0.1) + 2.0, "0.1"),
    (y(0.01), y(0.01) + 2.0, "0.01"),
    (y(0.001), y(0.001) + 2.0, "0.001"),
  ];
  let label_x = left - 2.0;
  let (right, label_y) = (w - 4.0, h - 3.0);
  let mid = x(0.0);

  rsx! {
    svg { view_box: "0 0 {w} {h}", width: "100%", style: "display:block;",
      for (gy, ty, label) in grid {
        line { key: "{label}", x1: "{left}", x2: "{right}", y1: "{gy:.1}", y2: "{gy:.1}", stroke: "#333", stroke_width: "0.5" }
        text { x: "{label_x}", y: "{ty:.1}", font_size: "6", fill: "#9aa4b2", text_anchor: "end", "{label}" }
      }
      polyline { points: "{normal}", fill: "none", stroke: "{AMBER}", stroke_width: "1" }
      for (i, (cx, cy)) in dots.iter().enumerate() {
        circle { key: "{i}", cx: "{cx:.1}", cy: "{cy:.1}", r: "1.6", fill: "{BLUE}" }
      }
      text { x: "{left}", y: "{label_y}", font_size: "7", fill: "#9aa4b2", "-6 std" }
      text { x: "{mid:.1}", y: "{label_y}", font_size: "7", fill: "#9aa4b2", text_anchor: "middle", "0" }
      text { x: "{right}", y: "{label_y}", font_size: "7", fill: "#9aa4b2", text_anchor: "end", "+6 std" }
      text { x: "{right}", y: "10", font_size: "7", fill: "{BLUE}", text_anchor: "end", "dots: simulated" }
      text { x: "{right}", y: "18", font_size: "7", fill: "{AMBER}", text_anchor: "end", "line: normal" }
    }
  }
}

/// Price impact on log-log axes with the fitted line and a slope-0.5 reference.
#[component]
fn ImpactPlot(points: Vec<(f64, f64)>, fit: Option<(f64, f64)>) -> Element {
  let pts: Vec<(f64, f64)> = points
    .iter()
    .filter(|p| p.0 > 0.0 && p.1 > 0.0)
    .map(|p| (p.0.ln(), p.1.ln()))
    .collect();
  if pts.len() < 3 {
    return rsx! { Empty {} };
  }
  let (w, h, left, top, bot) = (240.0_f64, 100.0_f64, 6.0_f64, 6.0_f64, 14.0_f64);
  let (pw, ph) = (w - left - 6.0, h - top - bot);
  let xmin = pts.iter().map(|p| p.0).fold(f64::MAX, f64::min);
  let xmax = pts.iter().map(|p| p.0).fold(f64::MIN, f64::max);
  let ymin = pts.iter().map(|p| p.1).fold(f64::MAX, f64::min);
  let ymax = pts.iter().map(|p| p.1).fold(f64::MIN, f64::max);
  let (xr, yr) = ((xmax - xmin).max(1e-9), (ymax - ymin).max(1e-9));
  let (xlo, xhi, ylo, yhi) = (
    xmin - 0.1 * xr,
    xmax + 0.1 * xr,
    ymin - 0.25 * yr,
    ymax + 0.25 * yr,
  );
  let px = |v: f64| left + (v - xlo) / (xhi - xlo) * pw;
  let py = |v: f64| top + (yhi - v) / (yhi - ylo) * ph;
  let dots: Vec<(f64, f64)> = pts.iter().map(|p| (px(p.0), py(p.1))).collect();

  let fit_line = fit.map(|(b, a)| (px(xlo), py(a + b * xlo), px(xhi), py(a + b * xhi)));
  let n = pts.len() as f64;
  let (xm, ym) = (
    pts.iter().map(|p| p.0).sum::<f64>() / n,
    pts.iter().map(|p| p.1).sum::<f64>() / n,
  );
  let reference = (
    px(xlo),
    py(ym + 0.5 * (xlo - xm)),
    px(xhi),
    py(ym + 0.5 * (xhi - xm)),
  );
  let label_y = h - 3.0;
  let right = w - 6.0;

  rsx! {
    svg { view_box: "0 0 {w} {h}", width: "100%", style: "display:block;overflow:hidden;",
      line { x1: "{reference.0:.1}", y1: "{reference.1:.1}", x2: "{reference.2:.1}", y2: "{reference.3:.1}", stroke: "{AMBER}", stroke_width: "0.8", stroke_dasharray: "3 2" }
      if let Some((x1, y1, x2, y2)) = fit_line {
        line { x1: "{x1:.1}", y1: "{y1:.1}", x2: "{x2:.1}", y2: "{y2:.1}", stroke: "{BLUE}", stroke_width: "0.8" }
      }
      for (i, (cx, cy)) in dots.iter().enumerate() {
        circle { key: "{i}", cx: "{cx:.1}", cy: "{cy:.1}", r: "2", fill: "{BLUE}" }
      }
      text { x: "{left}", y: "{label_y}", font_size: "7", fill: "#9aa4b2", "net signed volume (log)" }
      text { x: "{right}", y: "{label_y}", font_size: "7", fill: "{AMBER}", text_anchor: "end", "dashed: slope 0.5" }
    }
  }
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

#[component]
fn Fact(title: &'static str, verdict: Verdict, hint: &'static str, children: Element) -> Element {
  let (ok, text) = verdict;
  let dot = match ok {
    Some(true) => "#3fb950",
    Some(false) => AMBER,
    None => "#6b7686",
  };
  rsx! {
    div { style: "display:flex;flex-direction:column;gap:4px;padding:var(--size-sm);border:1px solid #333;",
      div { style: "display:flex;align-items:center;gap:6px;",
        span { style: "width:8px;height:8px;border-radius:50%;background:{dot};display:inline-block;" }
        strong { "{title}" }
      }
      {children}
      span { style: "font-size:0.85em;", "{text}" }
      span { style: "{MUTED}", "{hint}" }
    }
  }
}

#[component]
pub fn StylizedFacts(snap: Signal<Snapshot>) -> Element {
  let mut acc = use_signal(Accum::new);
  let mut facts = use_signal(Facts::default);
  let mut interval = use_signal(|| "1s".to_string());
  let mut auto_clear = use_signal(|| true);

  // Collect data from every new snapshot; recompute the statistics every few.
  use_effect(move || {
    let s = snap.read();
    if s.seq == 0 {
      return;
    }
    let mut a = acc.write();
    let mut cleared = false;

    if a.epoch != s.epoch || s.sim_time_s < a.last_sim_time {
      a.clear(0);
      a.epoch = s.epoch;
      a.params = Some(s.config.clone());
      a.last_sim_time = -1.0;
      cleared = true;
    } else if a.params.as_ref() != Some(&s.config) {
      if *auto_clear.peek() {
        a.clear((s.sim_time_s * 1e6) as u64);
        cleared = true;
      }
      a.params = Some(s.config.clone());
    }
    if cleared {
      facts.set(Facts::default());
    }
    if s.sim_time_s <= a.last_sim_time {
      return; // paused or a repeated snapshot: nothing new to learn
    }
    a.last_sim_time = s.sim_time_s;

    // new trades (the snapshot may carry a rolling tape, so skip ones already seen)
    let (last, start) = (a.last_trade_t, a.window_start_us);
    let mut newest = last;
    let mut added = false;
    for t in &s.trades {
      if t.t_us >= start && last.map_or(true, |l| t.t_us > l) {
        a.trades.push(t.clone());
        newest = Some(newest.map_or(t.t_us, |n| n.max(t.t_us)));
        added = true;
      }
    }
    a.last_trade_t = newest;
    if added {
      a.trades.sort_by_key(|t| t.t_us);
      if a.trades.len() > MAX_TRADES {
        let d = a.trades.len() - MAX_TRADES;
        a.trades.drain(..d);
      }
    }

    // candles: a snapshot carries the newly finished ones plus the one still forming
    // (which reappears with updated values), so upsert by timestamp
    for c in &s.candles {
      if c.t_us >= start {
        upsert(&mut a.candles, *c);
      }
    }
    if a.candles.len() > MAX_CANDLES {
      let d = a.candles.len() - MAX_CANDLES;
      a.candles.drain(..d);
    }

    // book sample: spread and depth measured from the touch
    let best_bid = s.bids.iter().map(|x| x.0).max();
    let best_ask = s.asks.iter().map(|x| x.0).min();
    if let (Some(bb), Some(ba)) = (best_bid, best_ask) {
      if ba > bb {
        let sp = (ba - bb) as usize;
        a.spread[sp.min(SPREAD_MAX) - 1] += 1;
        for &(p, q) in &s.bids {
          let d = (bb.saturating_sub(p)) as usize;
          if p <= bb && d < DEPTH_LEVELS {
            a.depth[d] += q as f64 * 0.5;
          }
        }
        for &(p, q) in &s.asks {
          let d = (p.saturating_sub(ba)) as usize;
          if p >= ba && d < DEPTH_LEVELS {
            a.depth[d] += q as f64 * 0.5;
          }
        }
        a.book_n += 1;
      }
    }

    if a
      .last_calc_seq
      .map_or(true, |l| s.seq.saturating_sub(l) >= RECALC_EVERY)
    {
      a.last_calc_seq = Some(s.seq);
      let us = interval_us(&interval.peek());
      facts.set(compute(&a, us));
    }
  });

  let f = facts.read().clone();
  let iv = interval.read().clone();
  let lag_end = format!("lag {LAGS} x {iv}");
  let flow_end = format!("order {LAGS}");

  rsx! {
    div { style: "display:flex;flex-direction:column;gap:var(--size-sm);",
      div { style: "display:flex;flex-direction:column;gap:var(--size-sm);padding:var(--size-sm);border:1px solid #333;",
        strong { "Stylized facts" }
        span { style: "{MUTED}",
          "Statistical fingerprints of real markets. A green dot means the simulation reproduces it. Amber means it doesn't (yet)."
        }
        div { style: "display:flex;gap:var(--size-sm);align-items:center;flex-wrap:wrap;",
          label { style: "display:flex;align-items:center;gap:4px;",
            "Sampling interval"
            select {
              value: "{iv}",
              onchange: move |e| {
                interval.set(e.value());
                let us = interval_us(&e.value());
                facts.set(compute(&acc.peek(), us));
              },
              for o in ["100ms", "500ms", "1s", "5s"] {
                option { key: "{o}", value: "{o}", selected: iv == o, "{o}" }
              }
            }
          }
          label { style: "display:flex;align-items:center;gap:4px;",
            input {
              r#type: "checkbox",
              checked: *auto_clear.read(),
              onchange: move |e| auto_clear.set(e.checked()),
            }
            "Restart when parameters change"
          }
          button {
            r#type: "button",
            onclick: move |_| {
              let start = (snap.peek().sim_time_s * 1e6) as u64;
              acc.write().clear(start);
              facts.set(Facts::default());
            },
            "Clear"
          }
        }
        span { style: "{MUTED}",
          "{f.n_returns} returns, {f.n_orders} market orders, {f.n_book} book samples collected"
        }
      }

      div { style: "display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:var(--size-sm);",
        Fact {
          title: "Returns are unpredictable",
          verdict: judge_returns(&f),
          hint: "Autocorrelation of price changes should hug zero (inside the dashed band). A small negative lag 1 from bid-ask bounce is normal.",
          Bars { values: f.ret_acf.clone(), band: Some(f.band), x0: "lag 1".to_string(), x1: lag_end.clone(), color: BLUE }
        }
        Fact {
          title: "Volatility clusters",
          verdict: judge_abs(&f),
          hint: "Autocorrelation of absolute price changes should be positive and decay slowly: big moves follow big moves.",
          Bars { values: f.abs_acf.clone(), band: Some(f.band), x0: "lag 1".to_string(), x1: lag_end.clone(), color: BLUE }
        }
        Fact {
          title: "Fat tails",
          verdict: judge_tails(&f),
          hint: "Standardised returns on a log axis. Real markets sit well above the normal curve in the tails.",
          TailPlot { density: f.tail.clone() }
        }
        Fact {
          title: "Order flow has memory",
          verdict: judge_flow(&f),
          hint: "Autocorrelation of buy/sell signs, one per market order. Real flow decays like a power law; a simple persistence rule decays geometrically.",
          Bars { values: f.flow_acf.clone(), band: Some(f.flow_band), x0: "order 1".to_string(), x1: flow_end.clone(), color: BLUE }
        }
        Fact {
          title: "Spread distribution",
          verdict: judge_spread(&f),
          hint: "Share of time at each spread, in ticks. Typically piled up at a few ticks with a long right tail.",
          Bars { values: f.spread.clone(), band: None, x0: "1 tick".to_string(), x1: format!("{SPREAD_MAX}+"), color: BLUE }
        }
        Fact {
          title: "Average book shape",
          verdict: judge_depth(&f),
          hint: "Average resting size per tick away from the best price. Real books are often thinnest at the touch and build up behind it.",
          Bars { values: f.depth.clone(), band: None, x0: "touch".to_string(), x1: format!("{} ticks", DEPTH_LEVELS - 1), color: BLUE }
        }
        Fact {
          title: "Square-root price impact",
          verdict: judge_impact(&f),
          hint: "Bigger net buying or selling moves the price more, but less than proportionally. Needs a few thousand intervals for a stable fit.",
          ImpactPlot { points: f.impact.points.clone(), fit: f.impact.fit }
        }
      }
    }
  }
}
