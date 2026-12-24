use crate::components::arch_diagram::ArchDiagram;
use dioxus::prelude::*;
use gloo_net::http::Request;
use gloo_timers::future::TimeoutFuture;
use lob_proto::ml::*;

const BOX: &str = "border:1px solid #333;padding:var(--size-lg);display:flex;flex-direction:column;gap:var(--size-md);";

async fn get<T: serde::de::DeserializeOwned>(path: &str) -> Option<T> {
  let r = Request::get(&format!("{}{path}", crate::http_base()))
    .send()
    .await
    .ok()?;
  if !r.ok() {
    return None;
  }
  postcard::from_bytes(&r.binary().await.ok()?).ok()
}

async fn post(path: &str, body: &[u8]) -> Result<(), String> {
  let r = Request::post(&format!("{}{path}", crate::http_base()))
    .body(js_sys::Uint8Array::from(body))
    .map_err(|e| e.to_string())?
    .send()
    .await
    .map_err(|_| "Cannot reach the server".to_string())?;
  if r.ok() {
    Ok(())
  } else {
    Err(r.text().await.unwrap_or_else(|_| r.status_text()))
  }
}

fn send(spec: JobSpec, mut error: Signal<String>) {
  spawn(async move {
    let Ok(body) = postcard::to_allocvec(&spec) else {
      return;
    };
    error.set(post("/ml/job", &body).await.err().unwrap_or_default());
  });
}

#[component]
fn Field(label: &'static str, value: Signal<String>) -> Element {
  rsx! {
    label { style: "display:flex;justify-content:space-between;gap:var(--size-md);",
      "{label}"
      input { style: "width:9rem;", value: "{value}", oninput: move |e| value.set(e.value()) }
    }
  }
}

#[component]
fn LossCurve(points: Vec<(u32, f64)>) -> Element {
  if points.len() < 2 {
    return rsx! { p { "The loss curve appears after the first 50 steps." } };
  }
  let lo = points.iter().map(|p| p.1).fold(f64::MAX, f64::min);
  let hi = points.iter().map(|p| p.1).fold(f64::MIN, f64::max);
  let last = points[points.len() - 1];
  let line = points
    .iter()
    .map(|(s, l)| {
      let x = *s as f64 / last.0.max(1) as f64 * 600.0;
      let y = 190.0 - (l - lo) / (hi - lo).max(1e-9) * 180.0;
      format!("{x:.1},{y:.1}")
    })
    .collect::<Vec<_>>()
    .join(" ");
  rsx! {
    svg { view_box: "0 0 600 200", width: "100%",
      polyline { points: "{line}", fill: "none", stroke: "#4c8bf5", stroke_width: "2" }
    }
    span { "Training loss {last.1:.4} (range {lo:.4} to {hi:.4})" }
  }
}

fn num(v: Option<f64>) -> String {
  v.map_or("-".into(), |v| format!("{v:.4}"))
}

#[component]
pub fn Lab() -> Element {
  let data = use_signal(|| "data".to_string());
  let run = use_signal(|| "baseline".to_string());
  let mut objective = use_signal(|| "supervised".to_string());
  let mut arch = use_signal(|| "cnn".to_string());
  let steps = use_signal(|| "2000".to_string());
  let batch = use_signal(|| "64".to_string());
  let lr = use_signal(|| "0.001".to_string());
  let window = use_signal(|| "50".to_string());
  let horizon = use_signal(|| "10".to_string());
  let seed = use_signal(|| "1".to_string());
  let mut error = use_signal(String::new);
  let mut status = use_signal(JobStatus::default);
  let mut runs = use_signal(Vec::<RunSummary>::new);

  // poll while this view exists; the run list is re-read every 5 s
  use_future(move || async move {
    for tick in 0u64.. {
      if let Some(s) = get::<JobStatus>("/ml/job").await {
        status.set(s);
      }
      if tick % 5 == 0 {
        if let Some(r) = get("/ml/runs").await {
          runs.set(r);
        }
      }
      TimeoutFuture::new(1000).await;
    }
  });

  let train = move |_| {
    let parsed = (|| {
      Some(JobSpec::Train {
        data: data(),
        run: run(),
        objective: objective(),
        arch: arch(),
        steps: steps().parse().ok()?,
        batch: batch().parse().ok()?,
        lr: lr().parse().ok()?,
        window: window().parse().ok()?,
        horizon: horizon().parse().ok()?,
        seed: seed().parse().ok()?,
      })
    })();
    match parsed {
      Some(spec) => send(spec, error),
      None => error.set("Check the numeric fields.".into()),
    }
  };

  let s = status();
  let running = s.state == JobState::Running;
  let state = match &s.state {
    JobState::Idle => "No job yet".to_string(),
    JobState::Running => format!("Running, step {} of {}", s.step, s.steps),
    JobState::Done => "Finished".into(),
    JobState::Failed(e) => format!("Failed ({e}). See the output below."),
    JobState::Stopped => "Stopped".into(),
  };
  let log = s.log.join("\n");

  rsx! {
    div { style: "display:grid;grid-template-columns:repeat(auto-fit,minmax(20rem,1fr));gap:var(--size-md);padding:var(--size-md);",
      div { style: BOX,
        strong { "Train a model" }
        Field { label: "Data folder", value: data }
        Field { label: "Run name", value: run }
        label { "Objective "
          select {
            onchange: move |e| {
              // the event model only accepts causal layers
              if e.value() == "event" { arch.set("mamba3".into()); }
              objective.set(e.value());
            },
            for o in ["supervised", "masked", "jepa", "event"] {
              option { value: o, selected: objective() == o, "{o}" }
            }
          }
        }
        label { "Architecture "
          select {
            onchange: move |e| arch.set(e.value()),
            for a in ["cnn", "transformer", "tlob", "mamba", "bimamba", "hybrid", "mamba2", "mamba3", "mamba3-mimo", "bimamba3", "mamba-last", "mamba3-last"] {
              option { value: a, selected: arch() == a, "{a}" }
            }
          }
        }
        Field { label: "Steps", value: steps }
        Field { label: "Batch size", value: batch }
        Field { label: "Learning rate", value: lr }
        Field { label: "Window", value: window }
        Field { label: "Horizon", value: horizon }
        Field { label: "Seed", value: seed }
        button { disabled: running, onclick: train, "Start training" }
        span { style: "color:#e74c3c;", "{error}" }
      }

      div { style: BOX,
        strong { "{state}" }
        LossCurve { points: s.losses.clone() }
        if running {
          button { onclick: move |_| { spawn(async move { error.set(post("/ml/stop", &[]).await.err().unwrap_or_default()); }); }, "Stop job" }
        }
        pre { style: "max-height:20rem;overflow:auto;font-size:0.75rem;", "{log}" }
      }

      div { style: "{BOX}grid-column:1/-1;overflow-x:auto;",
        strong { "Saved runs" }
        if runs.read().is_empty() {
          span { "Finished runs in runs/ show up here." }
        } else {
          table { style: "border-collapse:collapse;text-align:right;",
            tr {
              for h in ["Run", "Objective", "Architecture", "Accuracy", "IC", "Test loss", "Probe gain", ""] {
                th { "{h}" }
              }
            }
            for r in runs() {
              tr { key: "{r.name}",
                td { "{r.name}" }
                td { "{r.objective}" }
                td { "{r.arch}" }
                td { {num(r.accuracy)} }
                td { {num(r.ic)} }
                td { {num(r.test_loss)} }
                td { {num(r.probe_gain)} }
                td {
                  button {
                    disabled: running,
                    onclick: move |_| send(JobSpec::Probe { data: data(), run: r.name.clone() }, error),
                    "Probe again"
                  }
                }
              }
            }
          }
          span { "Probing uses the data folder above. Test losses compare only within one objective." }
        }
      div { style: "grid-column:1/-1;",
        ArchDiagram { arch: arch(), objective: objective(), window: window().parse().unwrap_or(50) }
      }
      }
    }
  }
}
