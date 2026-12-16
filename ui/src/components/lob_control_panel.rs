use dioxus::prelude::*;
use lob_proto::{Control, SimParams, Snapshot};

#[component]
fn Field(
  label: &'static str,
  mut value: Signal<String>,
  step: &'static str,
  min: &'static str,
) -> Element {
  rsx! {
    label {
      style: "display:flex;justify-content:space-between;align-items:center;gap:var(--size-sm);",
      "{label}"
      input {
        r#type: "number",
        style: "width:7rem;",
        step: "{step}",
        min: "{min}",
        value: "{value}",
        oninput: move |e| value.set(e.value()),
      }
    }
  }
}

#[component]
fn Heading(text: &'static str) -> Element {
  rsx! { div { style: "margin-top:var(--size-sm);color:#9aa4b2;font-size:0.85em;", "{text}" } }
}

/// Text state for every simulation parameter. Strings, so half-typed input like "1." survives until Apply.
#[derive(Clone, Copy)]
struct Fields {
  limit: Signal<String>,
  market: Signal<String>,
  cancel: Signal<String>,
  offset_scale: Signal<String>,
  limit_size: Signal<String>,
  market_size: Signal<String>,
  size_alpha: Signal<String>,
  size_cap: Signal<String>,
  flow_persist: Signal<String>,
  vol_kappa: Signal<String>,
  vol_sigma: Signal<String>,
  fund_sigma: Signal<String>,
  fund_weight: Signal<String>,
  offset_alpha: Signal<String>,
  tod_amp: Signal<String>,
  tod_period_s: Signal<String>,
  vol_liq: Signal<String>,
  jump_rate: Signal<String>,
  jump_scale: Signal<String>,
  jump_kick: Signal<String>,
}

fn use_fields() -> Fields {
  let d = SimParams::default();
  Fields {
    limit: use_signal(|| d.limit.to_string()),
    market: use_signal(|| d.market.to_string()),
    cancel: use_signal(|| d.cancel.to_string()),
    offset_scale: use_signal(|| d.offset_scale.to_string()),
    limit_size: use_signal(|| d.limit_size.to_string()),
    market_size: use_signal(|| d.market_size.to_string()),
    size_alpha: use_signal(|| d.size_alpha.to_string()),
    size_cap: use_signal(|| d.size_cap.to_string()),
    flow_persist: use_signal(|| d.flow_persist.to_string()),
    vol_kappa: use_signal(|| d.vol_kappa.to_string()),
    vol_sigma: use_signal(|| d.vol_sigma.to_string()),
    fund_sigma: use_signal(|| d.fund_sigma.to_string()),
    fund_weight: use_signal(|| d.fund_weight.to_string()),
    offset_alpha: use_signal(|| d.offset_alpha.to_string()),
    tod_amp: use_signal(|| d.tod_amp.to_string()),
    tod_period_s: use_signal(|| d.tod_period_s.to_string()),
    vol_liq: use_signal(|| d.vol_liq.to_string()),
    jump_rate: use_signal(|| d.jump_rate.to_string()),
    jump_scale: use_signal(|| d.jump_scale.to_string()),
    jump_kick: use_signal(|| d.jump_kick.to_string()),
  }
}

impl Fields {
  fn load(&mut self, p: &SimParams) {
    self.limit.set(p.limit.to_string());
    self.market.set(p.market.to_string());
    self.cancel.set(p.cancel.to_string());
    self.offset_scale.set(p.offset_scale.to_string());
    self.limit_size.set(p.limit_size.to_string());
    self.market_size.set(p.market_size.to_string());
    self.size_alpha.set(p.size_alpha.to_string());
    self.size_cap.set(p.size_cap.to_string());
    self.flow_persist.set(p.flow_persist.to_string());
    self.vol_kappa.set(p.vol_kappa.to_string());
    self.vol_sigma.set(p.vol_sigma.to_string());
    self.fund_sigma.set(p.fund_sigma.to_string());
    self.fund_weight.set(p.fund_weight.to_string());
    self.offset_alpha.set(p.offset_alpha.to_string());
    self.tod_amp.set(p.tod_amp.to_string());
    self.tod_period_s.set(p.tod_period_s.to_string());
    self.vol_liq.set(p.vol_liq.to_string());
    self.jump_rate.set(p.jump_rate.to_string());
    self.jump_scale.set(p.jump_scale.to_string());
    self.jump_kick.set(p.jump_kick.to_string());
  }

  fn parse(&self) -> Option<SimParams> {
    Some(SimParams {
      limit: self.limit.peek().trim().parse().ok()?,
      market: self.market.peek().trim().parse().ok()?,
      cancel: self.cancel.peek().trim().parse().ok()?,
      offset_scale: self.offset_scale.peek().trim().parse().ok()?,
      limit_size: self.limit_size.peek().trim().parse().ok()?,
      market_size: self.market_size.peek().trim().parse().ok()?,
      size_alpha: self.size_alpha.peek().trim().parse().ok()?,
      size_cap: self.size_cap.peek().trim().parse().ok()?,
      flow_persist: self.flow_persist.peek().trim().parse().ok()?,
      vol_kappa: self.vol_kappa.peek().trim().parse().ok()?,
      vol_sigma: self.vol_sigma.peek().trim().parse().ok()?,
      fund_sigma: self.fund_sigma.peek().trim().parse().ok()?,
      fund_weight: self.fund_weight.peek().trim().parse().ok()?,
      offset_alpha: self.offset_alpha.peek().trim().parse().ok()?,
      tod_amp: self.tod_amp.peek().trim().parse().ok()?,
      tod_period_s: self.tod_period_s.peek().trim().parse().ok()?,
      vol_liq: self.vol_liq.peek().trim().parse().ok()?,
      jump_rate: self.jump_rate.peek().trim().parse().ok()?,
      jump_scale: self.jump_scale.peek().trim().parse().ok()?,
      jump_kick: self.jump_kick.peek().trim().parse().ok()?,
    })
  }
}

#[component]
pub fn ControlPanel(snap: Signal<Snapshot>) -> Element {
  let ctl = use_coroutine_handle::<Control>();
  let mut f = use_fields();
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
    f.load(&p);
    speed.set(sp.to_string());
    seeded.set(true);
  });

  let apply = move |e: FormEvent| {
    e.prevent_default();
    let sp: Option<f64> = speed.peek().trim().parse().ok();
    match (f.parse(), sp) {
      (Some(p), Some(sp)) => {
        error.set(String::new());
        ctl.send(Control::SetParams(p));
        ctl.send(Control::SetSpeed(sp));
      }
      _ => error.set("Check the numbers (sizes must be whole numbers).".into()),
    }
  };

  let reset_defaults = move |_| {
    let d = SimParams::default();
    f.load(&d);
    speed.set("1".to_string());
    error.set(String::new());
    ctl.send(Control::SetParams(d));
    ctl.send(Control::SetSpeed(1.0));
  };

  rsx! {
    form {
      style: "display:flex;flex-direction:column;gap:var(--size-sm);padding:var(--size-sm);border:1px solid #333;",
      onsubmit: apply,
      strong { "Simulation" }

      Heading { text: "Base flow" }
      Field { label: "Limit rate (/s)", value: f.limit, step: "any", min: "0.1" }
      Field { label: "Market rate (/s)", value: f.market, step: "any", min: "0" }
      Field { label: "Cancel rate (/order/s)", value: f.cancel, step: "any", min: "0.01" }
      Field { label: "Offset scale (ticks)", value: f.offset_scale, step: "any", min: "0.1" }
      Field { label: "Limit size (mean)", value: f.limit_size, step: "1", min: "1" }
      Field { label: "Market size (mean)", value: f.market_size, step: "1", min: "1" }

      Heading { text: "Heavy-tailed sizes and offsets (0 = off, else >= 1.1; lower = fatter tail)" }
      Field { label: "Size tail index", value: f.size_alpha, step: "any", min: "0" }
      Field { label: "Size cap", value: f.size_cap, step: "1", min: "1" }
      Field { label: "Offset tail index", value: f.offset_alpha, step: "any", min: "0" }

      Heading { text: "Order-flow persistence (0.5 = none)" }
      Field { label: "P(same side as last)", value: f.flow_persist, step: "any", min: "0" }

      Heading { text: "Volatility clustering (noise 0 = off)" }
      Field { label: "Mean reversion (/s)", value: f.vol_kappa, step: "any", min: "0.001" }
      Field { label: "Noise", value: f.vol_sigma, step: "any", min: "0" }

      Heading { text: "Fundamental value (weight 0 = off)" }
      Field { label: "Volatility (ticks/sqrt s)", value: f.fund_sigma, step: "any", min: "0" }
      Field { label: "Weight in quote price", value: f.fund_weight, step: "any", min: "0" }

      Heading { text: "Time of day (amplitude 0 = off)" }
      Field { label: "Amplitude (0-0.95)", value: f.tod_amp, step: "any", min: "0" }
      Field { label: "Period (sim s)", value: f.tod_period_s, step: "any", min: "10" }

      Heading { text: "Run" }
      Field { label: "Speed (x)", value: speed, step: "any", min: "0" }

      Heading { text: "Volatility clustering (noise 0 = off)" }
            Field { label: "Mean reversion (/s)", value: f.vol_kappa, step: "any", min: "0.001" }
            Field { label: "Noise", value: f.vol_sigma, step: "any", min: "0" }
            Field { label: "Liquidity impact (0-1.5)", value: f.vol_liq, step: "any", min: "0" }

            Heading { text: "News jumps (rate 0 = off; needs fundamental weight > 0)" }
            Field { label: "Rate (/s)", value: f.jump_rate, step: "any", min: "0" }
            Field { label: "Mean size (ticks)", value: f.jump_scale, step: "any", min: "0.1" }
            Field { label: "Volatility kick", value: f.jump_kick, step: "any", min: "0" }

      div { style: "display:flex;gap:var(--size-sm);",
        button { r#type: "submit", "Apply" }
        button {
          r#type: "button",
          onclick: move |_| {
            let paused = snap.peek().paused;
            ctl.send(Control::Pause(!paused));
          },
          if snap.read().paused { "Resume" } else { "Pause" }
        }
        button { r#type: "button", onclick: reset_defaults, "Defaults" }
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
          "Reset"
        }
      }
      span { style: "color:#e74c3c;", "{error}" }
    }
  }
}
