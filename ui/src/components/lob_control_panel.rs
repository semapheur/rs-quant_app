use dioxus::prelude::*;
use lob_proto::{Control, SimParams, Snapshot};

// ---------------------------------------------------------------------------
// Parameter table: one row per SimParams field. The UI is generated from this,
// so adding a parameter means adding one `spec!` row (and listing it in a group).
// ---------------------------------------------------------------------------

trait Num {
  fn to_f64(self) -> f64;
  fn from_f64(v: f64) -> Self;
}
impl Num for f64 {
  fn to_f64(self) -> f64 {
    self
  }
  fn from_f64(v: f64) -> Self {
    v
  }
}
impl Num for u32 {
  fn to_f64(self) -> f64 {
    self as f64
  }
  fn from_f64(v: f64) -> Self {
    v.round().max(0.0) as u32
  }
}

struct Spec {
  key: &'static str,
  label: &'static str,
  tip: &'static str,
  min: f64,
  max: f64,
  step: f64,
  get: fn(&SimParams) -> f64,
  set: fn(&mut SimParams, f64),
}

macro_rules! spec {
  ($f:ident, $label:expr, $tip:expr, $min:expr, $max:expr, $step:expr) => {
    Spec {
      key: stringify!($f),
      label: $label,
      tip: $tip,
      min: $min,
      max: $max,
      step: $step,
      get: |p| Num::to_f64(p.$f),
      set: |p, v| p.$f = Num::from_f64(v),
    }
  };
}

const SPECS: &[Spec] = &[
  // Activity
  spec!(limit, "Limit orders per second", "Higher = a busier, deeper book.", 10.0, 500.0, 5.0),
  spec!(market, "Market orders per second", "Higher = more trades and faster price movement.", 0.0, 200.0, 1.0),
  spec!(cancel, "Cancel rate (per order per second)", "Higher = resting orders vanish sooner, so the book thins out.", 0.05, 3.0, 0.05),
  // Depth
  spec!(offset_scale, "Distance from price (ticks)", "Higher = liquidity sits further from the price and spreads widen.", 1.0, 20.0, 0.5),
  spec!(vol_liq, "Depth drain when volatile", "Higher = the book thins out more when the market gets wild.", 0.0, 1.5, 0.05),
  // Volatility
  spec!(vol_sigma, "Volatility swings", "Higher = calm and frantic spells alternate more strongly. 0 = constant activity.", 0.0, 0.5, 0.01),
  spec!(fund_sigma, "Underlying value drift", "Higher = the hidden fair price wanders more, so the market trends more.", 0.0, 2.0, 0.05),
  // News
  spec!(jump_rate, "News events per second", "Higher = sudden price jumps happen more often. 0 = none.", 0.0, 1.0, 0.01),
  spec!(jump_scale, "News size (ticks)", "Higher = bigger jumps when news hits.", 0.5, 15.0, 0.5),
  // Behaviour
  spec!(flow_persist, "Streakiness of trades", "Higher = longer runs of buying or selling. 0.5 = no memory.", 0.5, 0.95, 0.01),
  spec!(fund_weight, "Pull of underlying value", "Higher = quotes follow the hidden fair price instead of the current mid. 0 = off.", 0.0, 1.0, 0.05),
  // Advanced
  spec!(limit_size, "Limit order size (mean)", "Average size of resting orders.", 1.0, 1000.0, 1.0),
  spec!(market_size, "Market order size (mean)", "Average size of aggressive orders. Bigger = more price impact.", 1.0, 1000.0, 1.0),
  spec!(size_alpha, "Size tail index", "Lower = more occasional huge orders. 0 = every order the same size, otherwise 1.1 or more.", 0.0, 5.0, 0.1),
  spec!(size_cap, "Size cap", "Largest allowed order size.", 1.0, 5000.0, 1.0),
  spec!(offset_alpha, "Distance tail index", "Lower = more orders placed very far from the price. 0 = exponential distances, otherwise 1.1 or more.", 0.0, 5.0, 0.1),
  spec!(vol_kappa, "Volatility mean reversion (/s)", "Higher = volatile spells end sooner.", 0.001, 0.1, 0.001),
  spec!(jump_kick, "Volatility kick from news", "Higher = big news sets off a longer burst of volatility.", 0.0, 2.0, 0.05),
  spec!(tod_amp, "Time-of-day amplitude", "Busy at both ends of the session, quiet in the middle. 0 = flat.", 0.0, 0.95, 0.05),
  spec!(tod_period_s, "Session length (sim s)", "Length of one busy-quiet-busy cycle.", 10.0, 86400.0, 10.0),
];

fn spec(key: &str) -> &'static Spec {
  SPECS
    .iter()
    .find(|s| s.key == key)
    .expect("unknown param key")
}

// ---------------------------------------------------------------------------
// Grouping and presets
// ---------------------------------------------------------------------------

struct Group {
  title: &'static str,
  blurb: &'static str,
  sliders: &'static [&'static str],
  /// Param whose value 0 means "this group is off"; shows an on/off checkbox.
  master: Option<&'static str>,
}

const GROUPS: &[Group] = &[
  Group {
    title: "Activity",
    blurb: "How busy the market is.",
    sliders: &["limit", "market", "cancel"],
    master: None,
  },
  Group {
    title: "Depth",
    blurb: "How much liquidity sits in the book, and how close to the price.",
    sliders: &["offset_scale", "vol_liq"],
    master: None,
  },
  Group {
    title: "Volatility",
    blurb: "How much the market's mood and fair price move around.",
    sliders: &["vol_sigma", "fund_sigma"],
    master: None,
  },
  Group {
    title: "News",
    blurb: "Sudden jumps in fair price.",
    sliders: &["jump_rate", "jump_scale"],
    master: Some("jump_rate"),
  },
  Group {
    title: "Behaviour",
    blurb: "How traders react to each other and to value.",
    sliders: &["flow_persist", "fund_weight"],
    master: None,
  },
];

const ADVANCED: &[(&str, &[&str])] = &[
  (
    "Order sizes and tails",
    &[
      "limit_size",
      "market_size",
      "size_alpha",
      "size_cap",
      "offset_alpha",
    ],
  ),
  ("Volatility clustering", &["vol_kappa"]),
  ("News", &["jump_kick"]),
  ("Time of day", &["tod_amp", "tod_period_s"]),
];

struct Preset {
  name: &'static str,
  blurb: &'static str,
  make: fn() -> SimParams,
}

const PRESETS: &[Preset] = &[
  Preset {
    name: "Balanced",
    blurb: "All realism features on at moderate strength.",
    make: SimParams::default,
  },
  Preset {
    name: "Calm market",
    blurb: "Tight spreads, small moves, no news.",
    make: || SimParams {
      vol_sigma: 0.04,
      fund_sigma: 0.2,
      jump_rate: 0.0,
      flow_persist: 0.52,
      tod_amp: 0.1,
      ..SimParams::default()
    },
  },
  Preset {
    name: "Trending flow",
    blurb: "Long streaks of one-sided trading push the price along.",
    make: || SimParams {
      flow_persist: 0.88,
      market: 60.0,
      fund_weight: 0.2,
      vol_sigma: 0.15,
      ..SimParams::default()
    },
  },
  Preset {
    name: "News-driven",
    blurb: "Frequent, large jumps followed by bursts of volatility.",
    make: || SimParams {
      jump_rate: 0.15,
      jump_scale: 6.0,
      jump_kick: 0.8,
      fund_weight: 0.6,
      fund_sigma: 0.8,
      ..SimParams::default()
    },
  },
  Preset {
    name: "Thin book",
    blurb: "Little resting liquidity: wide spreads and big price impact.",
    make: || SimParams {
      limit: 90.0,
      cancel: 1.0,
      offset_scale: 10.0,
      limit_size: 4,
      market_size: 6,
      vol_liq: 1.2,
      ..SimParams::default()
    },
  },
  Preset {
    name: "Flash crash",
    blurb: "Fast trading, heavy news, liquidity evaporating under stress.",
    make: || SimParams {
      market: 120.0,
      limit: 140.0,
      cancel: 1.5,
      vol_sigma: 0.35,
      vol_kappa: 0.02,
      jump_rate: 0.4,
      jump_scale: 8.0,
      jump_kick: 1.0,
      vol_liq: 1.3,
      flow_persist: 0.85,
      fund_weight: 0.5,
      size_alpha: 1.6,
      offset_scale: 8.0,
      ..SimParams::default()
    },
  },
  Preset {
    name: "Baseline (random orders)",
    blurb: "Every realism feature off: pure random order flow. Compare against this to see what each feature adds.",
    make: || SimParams {
      size_alpha: 0.0,
      offset_alpha: 0.0,
      flow_persist: 0.5,
      vol_sigma: 0.0,
      fund_sigma: 0.0,
      fund_weight: 0.0,
      tod_amp: 0.0,
      jump_rate: 0.0,
      vol_liq: 0.0,
      ..SimParams::default()
    },
  },
];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn fmt(v: f64) -> String {
  let s = format!("{v:.3}");
  s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Write one parameter into the draft (clamped to its range) without sending it.
fn set_param(mut draft: Signal<SimParams>, key: &str, x: f64) {
  let s = spec(key);
  let mut p = *draft.peek();
  (s.set)(&mut p, x.clamp(s.min, s.max));
  draft.set(p);
}

/// Send the draft to the server.
fn commit(ctl: Coroutine<Control>, draft: Signal<SimParams>) {
  ctl.send(Control::SetParams(*draft.peek()));
}

const MUTED: &str = "color:#9aa4b2;font-size:0.8em;";

// ---------------------------------------------------------------------------
// Components
// ---------------------------------------------------------------------------

#[component]
fn Heading(text: &'static str) -> Element {
  rsx! { div { style: "margin-top:var(--size-sm);color:#9aa4b2;font-size:0.85em;", "{text}" } }
}

/// Slider: the value updates the draft while dragging and is sent on release.
/// Double-click resets it to the default value.
#[component]
fn Slider(param: &'static str, draft: Signal<SimParams>) -> Element {
  let ctl = use_coroutine_handle::<Control>();
  let s = spec(param);
  let p: SimParams = *draft.read();
  let v = (s.get)(&p);
  rsx! {
    div { style: "display:flex;flex-direction:column;gap:2px;", title: "{s.tip}",
      label { style: "display:flex;justify-content:space-between;",
        span { "{s.label}" }
        span { style: "{MUTED}font-variant-numeric:tabular-nums;", "{fmt(v)}" }
      }
      input {
        r#type: "range",
        min: "{s.min}",
        max: "{s.max}",
        step: "{s.step}",
        value: "{fmt(v)}",
        oninput: move |e| {
          if let Ok(x) = e.value().parse::<f64>() {
            set_param(draft, param, x);
          }
        },
        onchange: move |_| commit(ctl, draft),
        ondoubleclick: move |_| {
          let default = (s.get)(&SimParams::default());
          set_param(draft, param, default);
          commit(ctl, draft);
        },
      }
      span { style: "{MUTED}", "{s.tip}" }
    }
  }
}

/// Plain number box for the advanced section. Applies on change (blur/Enter),
/// so half-typed input like "1." is never overwritten.
#[component]
fn NumField(param: &'static str, mut draft: Signal<SimParams>) -> Element {
  let ctl = use_coroutine_handle::<Control>();
  let s = spec(param);
  let p: SimParams = *draft.read();
  let v = (s.get)(&p);
  rsx! {
    div { style: "display:flex;flex-direction:column;gap:2px;", title: "{s.tip}",
      label {
        style: "display:flex;justify-content:space-between;align-items:center;gap:var(--size-sm);",
        "{s.label}"
        input {
          r#type: "number",
          style: "width:7rem;",
          step: "any",
          min: "{s.min}",
          max: "{s.max}",
          value: "{fmt(v)}",
          onchange: move |e| match e.value().trim().parse::<f64>() {
            Ok(x) => {
              set_param(draft, param, x);
              commit(ctl, draft);
            }
            // reject garbage: re-render so the box shows the real value again
            Err(_) => {
              let current = *draft.peek();
              draft.set(current);
            }
          },
        }
      }
      span { style: "{MUTED}", "{s.tip}" }
    }
  }
}

#[component]
fn GroupBox(group: usize, mut draft: Signal<SimParams>) -> Element {
  let ctl = use_coroutine_handle::<Control>();
  let g = &GROUPS[group];
  let p: SimParams = *draft.read();
  let on = match g.master {
    Some(k) => (spec(k).get)(&p) > 0.0,
    None => true,
  };
  let needs_fundamental = g.master == Some("jump_rate") && on && p.fund_weight <= 0.0;
  let opacity = if on { "1" } else { "0.45" };

  rsx! {
    div { style: "display:flex;flex-direction:column;gap:var(--size-sm);padding:var(--size-sm);border:1px solid #333;",
      div { style: "display:flex;justify-content:space-between;align-items:center;",
        strong { "{g.title}" }
        if let Some(k) = g.master {
          label { style: "display:flex;align-items:center;gap:4px;{MUTED}",
            input {
              r#type: "checkbox",
              checked: on,
              onchange: move |e| {
                let x = if e.checked() { (spec(k).get)(&SimParams::default()) } else { 0.0 };
                set_param(draft, k, x);
                commit(ctl, draft);
              },
            }
            "On"
          }
        }
      }
      span { style: "{MUTED}", "{g.blurb}" }
      div { style: "display:flex;flex-direction:column;gap:var(--size-sm);opacity:{opacity};",
        for k in g.sliders {
          Slider { key: "{k}", param: *k, draft }
        }
      }
      if needs_fundamental {
        span { style: "color:#e0a030;font-size:0.8em;",
          "News has no effect while \"Pull of underlying value\" is 0."
        }
      }
    }
  }
}

#[component]
pub fn ControlPanel(snap: Signal<Snapshot>) -> Element {
  let ctl = use_coroutine_handle::<Control>();
  let mut draft = use_signal(SimParams::default);
  let mut speed = use_signal(|| "1".to_string());
  let mut seed = use_signal(|| "42".to_string());
  let mut seeded = use_signal(|| false);
  let mut error = use_signal(String::new);

  // adopt the server's actual values once, from the first snapshot
  use_effect(move || {
    let (seq, p, sp) = {
      let s = snap.read();
      (s.seq, s.params, s.speed)
    };
    if seq == 0 || *seeded.peek() {
      return;
    }
    draft.set(p);
    speed.set(sp.to_string());
    seeded.set(true);
  });

  let current = PRESETS
    .iter()
    .find(|p| (p.make)() == *draft.read())
    .map(|p| p.name);
  let blurb = match current {
    Some(name) => PRESETS
      .iter()
      .find(|p| p.name == name)
      .map(|p| p.blurb)
      .unwrap_or(""),
    None => "Custom: you changed a setting. Pick a scenario to start over.",
  };

  rsx! {
    div { style: "display:flex;flex-direction:column;gap:var(--size-sm);padding:var(--size-sm);border:1px solid #333;",
      strong { "Simulation" }

      // --- scenario picker ---
      label { style: "display:flex;flex-direction:column;gap:2px;",
        "Scenario"
        select {
          value: "{current.unwrap_or(\"Custom\")}",
          onchange: move |e| {
            let name = e.value();
            if let Some(p) = PRESETS.iter().find(|p| p.name == name) {
              draft.set((p.make)());
              commit(ctl, draft);
            }
          },
          for p in PRESETS {
            option { key: "{p.name}", value: "{p.name}", selected: current == Some(p.name), "{p.name}" }
          }
          if current.is_none() {
            option { value: "Custom", selected: true, disabled: true, "Custom" }
          }
        }
      }
      span { style: "{MUTED}", "{blurb}" }

      // --- run controls ---
      div { style: "display:flex;gap:var(--size-sm);align-items:center;",
        button {
          r#type: "button",
          onclick: move |_| {
            let paused = snap.peek().paused;
            ctl.send(Control::Pause(!paused));
          },
          if snap.read().paused { "Resume" } else { "Pause" }
        }
        label { style: "display:flex;align-items:center;gap:4px;",
          "Speed"
          input {
            r#type: "number",
            style: "width:4.5rem;",
            step: "any",
            min: "0",
            value: "{speed}",
            oninput: move |e| speed.set(e.value()),
            onchange: move |_| match speed.peek().trim().parse::<f64>() {
              Ok(sp) if sp >= 0.0 => {
                error.set(String::new());
                ctl.send(Control::SetSpeed(sp));
              }
              _ => error.set("Speed must be a number, 0 or more.".into()),
            },
          }
          "x"
        }
      }

      // --- grouped sliders ---
      for i in 0..GROUPS.len() {
        GroupBox { key: "{i}", group: i, draft }
      }

      // --- advanced ---
      details { style: "border:1px solid #333;padding:var(--size-sm);",
        summary { style: "cursor:pointer;", "Advanced parameters" }
        div { style: "display:flex;flex-direction:column;gap:var(--size-sm);margin-top:var(--size-sm);",
          for adv in ADVANCED {
            Heading { text: adv.0 }
            for k in adv.1 {
              NumField { key: "{k}", param: *k, draft }
            }
          }
        }
      }

      // --- reset / seed ---
      div { style: "display:flex;gap:var(--size-sm);",
        button {
          r#type: "button",
          onclick: move |_| {
            draft.set(SimParams::default());
            speed.set("1".to_string());
            error.set(String::new());
            commit(ctl, draft);
            ctl.send(Control::SetSpeed(1.0));
          },
          "Restore defaults"
        }
      }

      div { style: "display:flex;gap:var(--size-sm);align-items:center;",
        label { "Seed" }
        input {
          r#type: "number",
          style: "width:7rem;",
          step: "1",
          min: "0",
          value: "{seed}",
          oninput: move |e| seed.set(e.value()),
        }
        button {
          r#type: "button",
          onclick: move |_| match seed.peek().trim().parse::<u64>() {
            Ok(s) => {
              error.set(String::new());
              ctl.send(Control::Reset(s));
            }
            Err(_) => error.set("Seed must be a whole number.".into()),
          },
          "Restart with seed"
        }
      }
      span { style: "color:#e74c3c;", "{error}" }
    }
  }
}
