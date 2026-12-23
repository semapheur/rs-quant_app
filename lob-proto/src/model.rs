//! Model catalogue: which market mechanisms exist and what parameters each exposes.
//! Pure data, shared by the server (to build models) and the UI (to draw controls).
//! Adding a model = add a `ModelKind` variant, a `ModelInfo`, and the model in `lob-sim`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ModelKind {
  #[default]
  Stylized,
  Hawkes,
  Agents,
  QueueReactive,
}

impl ModelKind {
  pub const ALL: [ModelKind; 4] = [
    ModelKind::Stylized,
    ModelKind::Hawkes,
    ModelKind::Agents,
    ModelKind::QueueReactive,
  ];

  pub fn info(self) -> &'static ModelInfo {
    &MODELS[self as usize]
  }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ParamSpec {
  pub key: &'static str,
  pub label: &'static str,
  pub group: &'static str,
  pub tip: &'static str,
  pub min: f64,
  pub max: f64,
  pub step: f64,
  pub default: f64,
  /// true = slider in the main view; false = number box under "Advanced"
  pub simple: bool,
  /// true = the group header gets an on/off checkbox; 0 means off
  pub toggle: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Preset {
  pub name: &'static str,
  pub blurb: &'static str,
  /// overrides applied on top of the defaults
  pub set: &'static [(&'static str, f64)],
}

#[derive(Clone, Copy, Debug)]
pub struct ModelInfo {
  pub kind: ModelKind,
  pub name: &'static str,
  pub blurb: &'static str,
  pub specs: &'static [ParamSpec],
  pub presets: &'static [Preset],
}

/// A model choice plus its parameter values. Missing keys fall back to defaults,
/// and every read is clamped to the schema's range, so models never see bad input.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
pub struct ModelConfig {
  pub kind: ModelKind,
  pub values: BTreeMap<String, f64>,
}

impl Default for ModelConfig {
  fn default() -> Self {
    Self::new(ModelKind::default())
  }
}

impl ModelConfig {
  pub fn new(kind: ModelKind) -> Self {
    let values = kind
      .info()
      .specs
      .iter()
      .map(|s| (s.key.to_string(), s.default))
      .collect();
    Self { kind, values }
  }

  /// Defaults with the named preset applied ("Default" or an unknown name = plain defaults).
  pub fn preset(kind: ModelKind, name: &str) -> Self {
    let mut c = Self::new(kind);
    if let Some(p) = kind.info().presets.iter().find(|p| p.name == name) {
      for (k, v) in p.set {
        c.set(k, *v);
      }
    }
    c
  }

  pub fn set(&mut self, key: &str, v: f64) {
    self.values.insert(key.to_string(), v);
  }

  pub fn get(&self, key: &str) -> f64 {
    let stored = self.values.get(key).copied();
    match self.kind.info().specs.iter().find(|s| s.key == key) {
      Some(s) => match stored {
        Some(v) if v.is_finite() => v.clamp(s.min, s.max),
        _ => s.default,
      },
      None => stored.unwrap_or(0.0),
    }
  }

  pub fn get_u32(&self, key: &str) -> u32 {
    self.get(key).round().max(0.0) as u32
  }

  /// A complete config every model can run safely: all keys present, every value clamped
  /// to its schema range (NaN falls back to the default), plus per-model stability rules.
  pub fn sanitized(&self) -> Self {
    let mut out = Self::new(self.kind);
    for s in self.kind.info().specs {
      out.set(s.key, self.get(s.key));
    }
    if self.kind == ModelKind::Agents {
      // otherwise trend followers silently turn into contrarians
      let min_slow = 2.0 * out.get("chart_fast");
      if out.get("chart_slow") < min_slow {
        out.set("chart_slow", min_slow);
      }
    }
    if self.kind == ModelKind::Stylized {
      // 0 = feature off, otherwise a tail index above 1 (the mean must exist)
      for k in ["size_alpha", "offset_alpha"] {
        if out.get(k) < 1.1 {
          out.set(k, 0.0);
        }
      }
      // stationary std of the log-intensity stays <= 1
      let cap = (2.0 * out.get("vol_kappa")).sqrt();
      let v = out.get("vol_sigma").min(cap);
      out.set("vol_sigma", v);
    }
    out
  }
}

// ---------------------------------------------------------------------------
// Schema rows
// ---------------------------------------------------------------------------

/// ps!(key, label, group, tip, min, max, step, default, simple)
macro_rules! ps {
  ($k:expr, $label:expr, $group:expr, $tip:expr, $min:expr, $max:expr, $step:expr, $def:expr, $simple:expr) => {
    ParamSpec {
      key: $k,
      label: $label,
      group: $group,
      tip: $tip,
      min: $min,
      max: $max,
      step: $step,
      default: $def,
      simple: $simple,
      toggle: false,
    }
  };
}

const STYLIZED: &[ParamSpec] = &[
  ps!("limit", "Limit orders per second", "Activity", "Higher = a busier, deeper book.", 10.0, 500.0, 5.0, 200.0, true),
  ps!("market", "Market orders per second", "Activity", "Higher = more trades and faster price movement.", 0.0, 200.0, 1.0, 40.0, true),
  ps!("cancel", "Cancel rate (per order per second)", "Activity", "Higher = resting orders vanish sooner, so the book thins out.", 0.05, 3.0, 0.05, 0.5, true),
  ps!("offset_scale", "Distance from price (ticks)", "Depth", "Higher = liquidity sits further from the price and spreads widen.", 1.0, 20.0, 0.5, 6.0, true),
  ps!("vol_liq", "Depth drain when volatile", "Depth", "Higher = the book thins out more when the market gets wild.", 0.0, 1.5, 0.05, 0.8, true),
  ps!("vol_sigma", "Volatility swings", "Volatility", "Higher = calm and frantic spells alternate more strongly. 0 = constant activity. The server caps it at sqrt(2 x mean reversion) to keep activity stable.", 0.0, 0.5, 0.01, 0.12, true),
  ps!("fund_sigma", "Underlying value drift", "Volatility", "Higher = the hidden fair price wanders more, so the market trends more.", 0.0, 2.0, 0.05, 0.5, true),
  ParamSpec {
    toggle: true,
    ..ps!("jump_rate", "News events per second", "News", "Higher = sudden price jumps happen more often. Needs a pull of underlying value above 0.", 0.0, 1.0, 0.01, 0.02, true)
  },
  ps!("jump_scale", "News size (ticks)", "News", "Higher = bigger jumps when news hits.", 0.5, 15.0, 0.5, 3.0, true),
  ps!("flow_persist", "Streakiness of trades", "Behaviour", "Higher = longer runs of buying or selling. 0.5 = no memory.", 0.5, 0.95, 0.01, 0.6, true),
  ps!("fund_weight", "Pull of underlying value", "Behaviour", "Higher = quotes follow the hidden fair price instead of the current mid. 0 = off.", 0.0, 1.0, 0.05, 0.3, true),
  ps!("limit_size", "Limit order size (mean)", "Sizes and tails", "Average size of resting orders.", 1.0, 1000.0, 1.0, 10.0, false),
  ps!("market_size", "Market order size (mean)", "Sizes and tails", "Average size of aggressive orders. Bigger = more price impact.", 1.0, 1000.0, 1.0, 5.0, false),
  ps!("size_alpha", "Size tail index", "Sizes and tails", "Lower = more occasional huge orders. 0 = every order the same size, otherwise 1.1 or more.", 0.0, 5.0, 0.1, 2.2, false),
  ps!("size_cap", "Size cap", "Sizes and tails", "Largest allowed order size.", 1.0, 5000.0, 1.0, 200.0, false),
  ps!("offset_alpha", "Distance tail index", "Sizes and tails", "Lower = more orders placed very far from the price. 0 = exponential distances, otherwise 1.1 or more.", 0.0, 5.0, 0.1, 2.5, false),
  ps!("vol_kappa", "Volatility mean reversion (/s)", "Volatility clustering", "Higher = volatile spells end sooner.", 0.001, 0.1, 0.001, 0.01, false),
  ps!("jump_kick", "Volatility kick from news", "News detail", "Higher = big news sets off a longer burst of volatility.", 0.0, 2.0, 0.05, 0.5, false),
  ps!("tod_amp", "Time-of-day amplitude", "Time of day", "Busy at both ends of the session, quiet in the middle. 0 = flat.", 0.0, 0.95, 0.05, 0.3, false),
  ps!("tod_period_s", "Session length (sim s)", "Time of day", "Length of one busy-quiet-busy cycle.", 10.0, 86400.0, 10.0, 3600.0, false),
];

const STYLIZED_PRESETS: &[Preset] = &[
  Preset { name: "Calm market", blurb: "Tight spreads, small moves, no news.", set: &[("vol_sigma", 0.04), ("fund_sigma", 0.2), ("jump_rate", 0.0), ("flow_persist", 0.52), ("tod_amp", 0.1)] },
  Preset { name: "Trending flow", blurb: "Long streaks of one-sided trading push the price along.", set: &[("flow_persist", 0.88), ("market", 60.0), ("fund_weight", 0.2), ("vol_sigma", 0.15)] },
  Preset { name: "News-driven", blurb: "Frequent, large jumps followed by bursts of volatility.", set: &[("jump_rate", 0.15), ("jump_scale", 6.0), ("jump_kick", 0.8), ("fund_weight", 0.6), ("fund_sigma", 0.8)] },
  Preset { name: "Thin book", blurb: "Little resting liquidity: wide spreads and big price impact.", set: &[("limit", 90.0), ("cancel", 1.0), ("offset_scale", 10.0), ("limit_size", 4.0), ("market_size", 6.0), ("vol_liq", 1.2)] },
  Preset {
    name: "Flash crash",
    blurb: "Fast trading, heavy news, liquidity evaporating under stress.",
    set: &[("market", 120.0), ("limit", 140.0), ("cancel", 1.5), ("vol_sigma", 0.3), ("vol_kappa", 0.05), ("jump_rate", 0.4), ("jump_scale", 8.0), ("jump_kick", 1.0), ("vol_liq", 1.3), ("flow_persist", 0.85), ("fund_weight", 0.5), ("size_alpha", 1.6), ("offset_scale", 8.0)],
  },
  Preset {
    name: "Baseline (random orders)",
    blurb: "Every realism feature off: pure random order flow. Compare against this to see what each feature adds.",
    set: &[("size_alpha", 0.0), ("offset_alpha", 0.0), ("flow_persist", 0.5), ("vol_sigma", 0.0), ("fund_sigma", 0.0), ("fund_weight", 0.0), ("tod_amp", 0.0), ("jump_rate", 0.0), ("vol_liq", 0.0)],
  },
];

const HAWKES: &[ParamSpec] = &[
  ps!("limit", "Limit orders per second", "Activity", "Higher = a busier, deeper book.", 10.0, 500.0, 5.0, 200.0, true),
  ps!("mu", "Base market orders per second", "Activity", "Background rate of market orders before any clustering. Long-run rate = this / (1 - clustering).", 1.0, 100.0, 1.0, 15.0, true),
  ps!("cancel", "Cancel rate (per order per second)", "Activity", "Higher = resting orders vanish sooner.", 0.05, 3.0, 0.05, 0.5, true),
  ps!("branching", "Clustering strength", "Self-excitation", "Each market order triggers this many more on average. 0 = no clustering; close to 1 = cascades that barely stop.", 0.0, 0.95, 0.01, 0.6, true),
  ps!("beta", "Memory decay (/s)", "Self-excitation", "Higher = a burst fades faster. Lower = bursts last longer.", 0.1, 20.0, 0.1, 2.0, true),
  ps!("side_bias", "Same-side share", "Self-excitation", "How much of the triggered flow is on the same side. 0.5 = bursts have no direction; near 1 = one-sided runs.", 0.5, 1.0, 0.01, 0.7, true),
  ps!("thinning", "Depth drain in bursts", "Depth", "Higher = liquidity moves away from the price while a burst is under way.", 0.0, 2.0, 0.05, 0.5, true),
  ps!("offset_scale", "Distance from price (ticks)", "Depth", "Higher = liquidity sits further from the price.", 1.0, 20.0, 0.5, 6.0, true),
  ps!("limit_size", "Limit order size", "Sizes", "Size of resting orders.", 1.0, 1000.0, 1.0, 10.0, false),
  ps!("market_size", "Market order size", "Sizes", "Size of aggressive orders. Bigger = more price impact.", 1.0, 1000.0, 1.0, 5.0, false),
];

const HAWKES_PRESETS: &[Preset] = &[
  Preset {
    name: "No clustering (Poisson)",
    blurb: "Plain random arrivals: the reference case.",
    set: &[("branching", 0.0), ("mu", 37.0)],
  },
  Preset {
    name: "Mild clustering",
    blurb: "Occasional short bursts.",
    set: &[("branching", 0.4), ("mu", 24.0)],
  },
  Preset {
    name: "Near-critical",
    blurb: "Long, self-sustaining bursts of activity.",
    set: &[("branching", 0.9), ("beta", 1.0), ("mu", 4.0)],
  },
  Preset {
    name: "Cascade",
    blurb: "One-sided runs that drain liquidity as they go.",
    set: &[
      ("branching", 0.92),
      ("side_bias", 0.9),
      ("thinning", 1.5),
      ("mu", 3.0),
    ],
  },
];

const AGENTS: &[ParamSpec] = &[
  ps!("noise_market", "Noise market orders per second", "Noise traders", "Random buying and selling with no view. The background churn.", 0.0, 100.0, 1.0, 15.0, true),
  ps!("noise_limit", "Noise limit orders per second", "Noise traders", "Random resting orders near the price.", 0.0, 400.0, 5.0, 120.0, true),
  ps!("fund_rate", "Value investors: activity", "Value investors", "Trade against mispricing: buy when the price is below fair value, sell when above. Pulls price back.", 0.0, 100.0, 1.0, 20.0, true),
  ps!("fund_scale", "Value investors: patience (ticks)", "Value investors", "How far from fair value before they trade at full speed. Higher = more patient.", 0.5, 20.0, 0.5, 4.0, true),
  ps!("fund_sigma", "Fair value drift", "Value investors", "How fast the hidden fair value wanders. Higher = more to react to.", 0.0, 2.0, 0.05, 0.4, true),
  ps!("chart_rate", "Trend followers: activity", "Trend followers", "Buy after rises and sell after falls. Pushes price further, creating bubbles and crashes.", 0.0, 100.0, 1.0, 10.0, true),
  ps!("chart_scale", "Trend followers: sensitivity (ticks)", "Trend followers", "Trend size that makes them trade at full speed. Lower = jumpier.", 0.1, 10.0, 0.1, 1.5, true),
  ps!("mm_rate", "Market maker: quote updates per second", "Market maker", "How often the market maker posts a fresh pair of quotes. 0 = no market maker.", 0.0, 300.0, 5.0, 80.0, true),
  ps!("mm_half_spread", "Market maker: half-spread (ticks)", "Market maker", "Distance of quotes from the price. Higher = wider spreads, more profit per trade.", 0.5, 10.0, 0.5, 2.0, true),
  ps!("mm_skew", "Market maker: lean against flow", "Market maker", "Shifts quotes against recent one-sided trading to shed inventory. 0 = ignores flow.", 0.0, 2.0, 0.05, 0.3, true),
  ps!("mm_risk", "Market maker: widens when volatile", "Market maker", "Extra spread per unit of recent volatility.", 0.0, 5.0, 0.1, 1.0, true),
  ps!("cancel", "Cancel rate (per order per second)", "Book", "Higher = resting orders vanish sooner.", 0.05, 3.0, 0.05, 0.5, true),
  ps!("offset_scale", "Noise order distance (ticks)", "Book", "Typical distance of noise limit orders from the price.", 1.0, 20.0, 0.5, 6.0, true),
  ps!("chart_fast", "Trend window: fast (s)", "Trend followers detail", "Short average used to detect the trend.", 0.5, 30.0, 0.5, 2.0, false),
  ps!("chart_slow", "Trend window: slow (s)", "Trend followers detail", "Long average the fast one is compared with.", 2.0, 300.0, 1.0, 20.0, false),
  ps!("limit_size", "Limit order size", "Sizes", "Size of resting orders.", 1.0, 1000.0, 1.0, 10.0, false),
  ps!("market_size", "Market order size", "Sizes", "Size of aggressive orders.", 1.0, 1000.0, 1.0, 5.0, false),
];

const AGENTS_PRESETS: &[Preset] = &[
  Preset {
    name: "Noise only",
    blurb: "Just random traders and a market maker: no views, no trends.",
    set: &[("fund_rate", 0.0), ("chart_rate", 0.0)],
  },
  Preset {
    name: "Value investors dominate",
    blurb: "Mispricings are corrected quickly; price hugs fair value.",
    set: &[("fund_rate", 60.0), ("chart_rate", 0.0)],
  },
  Preset {
    name: "Trend followers dominate",
    blurb: "Moves feed on themselves; expect runs and sharp reversals.",
    set: &[("chart_rate", 45.0), ("fund_rate", 8.0)],
  },
  Preset {
    name: "Bubble and crash",
    blurb: "Trend followers outrun patient value investors until the gap snaps shut.",
    set: &[
      ("chart_rate", 50.0),
      ("chart_scale", 0.5),
      ("fund_rate", 10.0),
      ("fund_scale", 10.0),
    ],
  },
  Preset {
    name: "No market maker",
    blurb: "Nobody quotes continuously: thin book, wide spreads, jumpy prices.",
    set: &[("mm_rate", 0.0)],
  },
];

const QUEUE_REACTIVE: &[ParamSpec] = &[
  ps!("add", "Order arrivals per level per second", "Activity", "Rate of new orders at an empty price level. Busy queues attract fewer.", 1.0, 100.0, 1.0, 30.0, true),
  ps!("market", "Market orders per second", "Activity", "Rate when the opposite queue is empty. Shrinks as that queue grows.", 0.0, 200.0, 1.0, 40.0, true),
  ps!("cancel", "Cancel rate (per order per second)", "Activity", "Higher = queues drain faster.", 0.05, 3.0, 0.05, 0.5, true),
  ps!("q_ref", "Queue size that halves arrivals", "Queue feedback", "In orders. Lower = queues repel new orders sooner, so books stay thin and shallow.", 1.0, 50.0, 1.0, 8.0, true),
  ps!("decay", "Interest in deeper levels", "Queue feedback", "How much less arrival activity each tick further from the touch. 1 = flat, lower = concentrated at the touch.", 0.3, 1.0, 0.05, 0.7, true),
  ps!("improve", "Spread-closing orders per second", "Queue feedback", "New orders placed inside a wide spread. Higher = gaps close faster.", 0.0, 50.0, 1.0, 15.0, true),
  ps!("limit_size", "Limit order size", "Sizes", "Size of resting orders. Queue sizes are counted in multiples of this.", 1.0, 1000.0, 1.0, 10.0, false),
  ps!("market_size", "Market order size", "Sizes", "Size of aggressive orders.", 1.0, 1000.0, 1.0, 5.0, false),
];

const QUEUE_REACTIVE_PRESETS: &[Preset] = &[
  Preset {
    name: "Deep book",
    blurb: "Queues tolerate many orders before arrivals slow.",
    set: &[("q_ref", 30.0), ("add", 50.0)],
  },
  Preset {
    name: "Thin, fragile book",
    blurb: "Small queues, so touch levels empty often and prices jump.",
    set: &[("q_ref", 3.0), ("add", 12.0), ("improve", 6.0)],
  },
];

const MODELS: &[ModelInfo] = &[
  ModelInfo {
    kind: ModelKind::Stylized,
    name: "Stylized",
    blurb: "Random order flow plus switchable realism features: heavy tails, volatility clusters, news jumps, a hidden fair value.",
    specs: STYLIZED,
    presets: STYLIZED_PRESETS,
  },
  ModelInfo {
    kind: ModelKind::Hawkes,
    name: "Hawkes order flow",
    blurb: "Market orders trigger more market orders. Bursts and one-sided runs come from the order flow itself, with no hidden volatility variable.",
    specs: HAWKES,
    presets: HAWKES_PRESETS,
  },
  ModelInfo {
    kind: ModelKind::Agents,
    name: "Agent-based",
    blurb: "Noise traders, value investors, trend followers and a market maker, each with a simple rule. See which group causes which behaviour.",
    specs: AGENTS,
    presets: AGENTS_PRESETS,
  },
  ModelInfo {
    kind: ModelKind::QueueReactive,
    name: "Queue-reactive",
    blurb: "Order arrivals depend on how long the queue at each price level already is. Gives realistic book shapes and spread dynamics.",
    specs: QUEUE_REACTIVE,
    presets: QUEUE_REACTIVE_PRESETS,
  },
];
