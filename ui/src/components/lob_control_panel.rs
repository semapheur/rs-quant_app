use dioxus::prelude::*;
use lob_proto::{Control, ModelConfig, ModelKind, ParamSpec, Snapshot};

// The whole panel is generated from the schema in `lob_proto::model`: the model
// picker lists `ModelKind::ALL`, presets come from `ModelInfo::presets`, and each
// parameter's slider or number box comes from its `ParamSpec`. A new model or
// parameter needs no change here.

const MUTED: &str = "color:#9aa4b2;font-size:0.8em;";

fn fmt(v: f64) -> String {
  let s = format!("{v:.3}");
  s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Group specs by `group`, in order of first appearance.
fn grouped(
  specs: &'static [ParamSpec],
  simple: bool,
) -> Vec<(&'static str, Vec<&'static ParamSpec>)> {
  let mut out: Vec<(&'static str, Vec<&'static ParamSpec>)> = Vec::new();
  for s in specs.iter().filter(|s| s.simple == simple) {
    match out.iter_mut().find(|g| g.0 == s.group) {
      Some(g) => g.1.push(s),
      None => out.push((s.group, vec![s])),
    }
  }
  out
}

/// Write one parameter into the draft (clamped to its range) without sending it.
fn set_param(mut draft: Signal<ModelConfig>, spec: &ParamSpec, x: f64) {
  let mut c: ModelConfig = (*draft.peek()).clone();
  c.set(spec.key, x.clamp(spec.min, spec.max));
  draft.set(c);
}

/// Send the draft to the server.
fn commit(ctl: Coroutine<Control>, draft: Signal<ModelConfig>) {
  ctl.send(Control::SetConfig((*draft.peek()).clone()));
}

#[component]
fn Heading(text: &'static str) -> Element {
  rsx! { div { style: "margin-top:var(--size-sm);color:#9aa4b2;font-size:0.85em;", "{text}" } }
}

/// Slider: updates the draft while dragging, sends on release, double-click resets.
#[component]
fn Slider(spec: &'static ParamSpec, draft: Signal<ModelConfig>) -> Element {
  let ctl = use_coroutine_handle::<Control>();
  let v = draft.read().get(spec.key);
  rsx! {
    div { style: "display:flex;flex-direction:column;gap:2px;", title: "{spec.tip}",
      label { style: "display:flex;justify-content:space-between;",
        span { "{spec.label}" }
        span { style: "{MUTED}font-variant-numeric:tabular-nums;", "{fmt(v)}" }
      }
      input {
        r#type: "range",
        min: "{spec.min}",
        max: "{spec.max}",
        step: "{spec.step}",
        value: "{fmt(v)}",
        oninput: move |e| {
          if let Ok(x) = e.value().parse::<f64>() {
            set_param(draft, spec, x);
          }
        },
        onchange: move |_| commit(ctl, draft),
        ondoubleclick: move |_| {
          set_param(draft, spec, spec.default);
          commit(ctl, draft);
        },
      }
      span { style: "{MUTED}", "{spec.tip}" }
    }
  }
}

/// Number box for the advanced section. Applies on change (blur/Enter), so
/// half-typed input like "1." is never overwritten.
#[component]
fn NumField(spec: &'static ParamSpec, mut draft: Signal<ModelConfig>) -> Element {
  let ctl = use_coroutine_handle::<Control>();
  let v = draft.read().get(spec.key);
  rsx! {
    div { style: "display:flex;flex-direction:column;gap:2px;", title: "{spec.tip}",
      label {
        style: "display:flex;justify-content:space-between;align-items:center;gap:var(--size-sm);",
        "{spec.label}"
        input {
          r#type: "number",
          style: "width:7rem;",
          step: "any",
          min: "{spec.min}",
          max: "{spec.max}",
          value: "{fmt(v)}",
          onchange: move |e| match e.value().trim().parse::<f64>() {
            Ok(x) => {
              set_param(draft, spec, x);
              commit(ctl, draft);
            }
            // reject garbage: re-render so the box shows the real value again
            Err(_) => {
              let current: ModelConfig = (*draft.peek()).clone();
              draft.set(current);
            }
          },
        }
      }
      span { style: "{MUTED}", "{spec.tip}" }
    }
  }
}

#[component]
fn GroupBox(
  title: &'static str,
  specs: Vec<&'static ParamSpec>,
  mut draft: Signal<ModelConfig>,
) -> Element {
  let ctl = use_coroutine_handle::<Control>();
  let toggle = specs.iter().find(|s| s.toggle).copied();
  let on = toggle.map_or(true, |t| draft.read().get(t.key) > 0.0);
  let opacity = if on { "1" } else { "0.45" };

  rsx! {
    div { style: "display:flex;flex-direction:column;gap:var(--size-sm);padding:var(--size-sm);border:1px solid #333;",
      div { style: "display:flex;justify-content:space-between;align-items:center;",
        strong { "{title}" }
        if let Some(t) = toggle {
          label { style: "display:flex;align-items:center;gap:4px;{MUTED}",
            input {
              r#type: "checkbox",
              checked: on,
              onchange: move |e| {
                let x = if e.checked() { t.default } else { 0.0 };
                set_param(draft, t, x);
                commit(ctl, draft);
              },
            }
            "On"
          }
        }
      }
      div { style: "display:flex;flex-direction:column;gap:var(--size-sm);opacity:{opacity};",
        for s in specs.iter().copied() {
          Slider { key: "{s.key}", spec: s, draft }
        }
      }
    }
  }
}

#[component]
pub fn ControlPanel(snap: Signal<Snapshot>) -> Element {
  let ctl = use_coroutine_handle::<Control>();
  let mut draft = use_signal(ModelConfig::default);
  let mut speed = use_signal(|| "1".to_string());
  let mut seed = use_signal(|| "42".to_string());
  let mut seeded = use_signal(|| false);
  let mut error = use_signal(String::new);

  // adopt the server's actual model and values once, from the first snapshot
  use_effect(move || {
    let (seq, cfg, sp) = {
      let s = snap.read();
      (s.seq, s.config.clone(), s.speed)
    };
    if seq == 0 || *seeded.peek() {
      return;
    }
    draft.set(cfg);
    speed.set(sp.to_string());
    seeded.set(true);
  });

  let kind = draft.read().kind;
  let info = kind.info();
  let simple = grouped(info.specs, true);
  let advanced = grouped(info.specs, false);

  // which preset (if any) the current values match
  let preset_names: Vec<&'static str> = std::iter::once("Default")
    .chain(info.presets.iter().map(|p| p.name))
    .collect();
  let names_for_change = preset_names.clone();
  let current = preset_names
    .iter()
    .copied()
    .find(|n| ModelConfig::preset(kind, n) == *draft.read());
  let preset_blurb = match current {
    Some("Default") => "Every parameter at its starting value.",
    Some(name) => info
      .presets
      .iter()
      .find(|p| p.name == name)
      .map_or("", |p| p.blurb),
    None => "Custom: you changed a setting. Pick a scenario to start over.",
  };

  rsx! {
    div { style: "display:flex;flex-direction:column;gap:var(--size-sm);padding:var(--size-sm);border:1px solid #333;",
      strong { "Simulation" }

      // --- model picker ---
      label { style: "display:flex;flex-direction:column;gap:2px;",
        "Market model"
        select {
          value: "{info.name}",
          onchange: move |e| {
            let name = e.value();
            if let Some(k) = ModelKind::ALL.iter().find(|k| k.info().name == name) {
              draft.set(ModelConfig::new(*k));
              commit(ctl, draft);
            }
          },
          for k in ModelKind::ALL {
            option { key: "{k.info().name}", value: "{k.info().name}", selected: k == kind, "{k.info().name}" }
          }
        }
      }
      span { style: "{MUTED}", "{info.blurb}" }
      span { style: "{MUTED}", "Switching model restarts the simulation." }

      // --- scenario picker ---
      label { style: "display:flex;flex-direction:column;gap:2px;",
        "Scenario"
        select {
          value: "{current.unwrap_or(\"Custom\")}",
          onchange: move |e| {
            let name = e.value();
            if names_for_change.contains(&name.as_str()) {
              draft.set(ModelConfig::preset(kind, &name));
              commit(ctl, draft);
            }
          },
          for n in preset_names.iter().copied() {
            option { key: "{n}", value: "{n}", selected: current == Some(n), "{n}" }
          }
          if current.is_none() {
            option { value: "Custom", selected: true, disabled: true, "Custom" }
          }
        }
      }
      span { style: "{MUTED}", "{preset_blurb}" }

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

      // --- grouped sliders, straight from the schema ---
      for g in simple {
        GroupBox { key: "{kind:?}-{g.0}", title: g.0, specs: g.1, draft }
      }

      // --- advanced ---
      if !advanced.is_empty() {
        details { style: "border:1px solid #333;padding:var(--size-sm);",
          summary { style: "cursor:pointer;", "Advanced parameters" }
          div { style: "display:flex;flex-direction:column;gap:var(--size-sm);margin-top:var(--size-sm);",
            for g in advanced {
              Heading { key: "{kind:?}-{g.0}", text: g.0 }
              for s in g.1.iter().copied() {
                NumField { key: "{kind:?}-{s.key}", spec: s, draft }
              }
            }
          }
        }
      }

      // --- reset / seed ---
      div { style: "display:flex;gap:var(--size-sm);",
        button {
          r#type: "button",
          onclick: move |_| {
            draft.set(ModelConfig::new(kind));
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
