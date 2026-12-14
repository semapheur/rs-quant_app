mod candle_chart_control;
mod components;
mod renderer;

use dioxus::prelude::*;
use futures::StreamExt;
use gloo_net::websocket::{futures::WebSocket, Message};
use lob_proto::Snapshot;

use candle_chart_control::{fetch_history, ChartCell};
use components::candle_chart::CandleChart;

static MAIN_CSS: Asset = asset!("./assets/main.css");

pub fn http_base() -> String {
  if cfg!(debug_assertions) {
    "http://127.0.0.1:8081".into()
  } else {
    String::new()
  }
}

pub fn ws_url() -> String {
  if cfg!(debug_assertions) {
    "ws://127.0.0.1:8081/ws".into()
  } else {
    let loc = web_sys::window().unwrap().location();
    let proto = if loc.protocol().unwrap_or_default() == "https:" {
      "wss"
    } else {
      "ws"
    };
    format!("{proto}://{}/ws", loc.host().unwrap_or_default())
  }
}

fn main() {
  dioxus::launch(App);
}

#[component]
fn App() -> Element {
  let mut snap = use_signal(Snapshot::default);
  let chart: ChartCell = use_context_provider(|| ChartCell::default());
  let mut axis_tick = use_context_provider(|| Signal::new(0u32));

  use_future(move || {
    let chart = chart.clone();
    async move {
      let ws = match WebSocket::open(&ws_url()) {
        Ok(w) => w,
        Err(e) => {
          web_sys::console::error_1(&format!("ws open: {e:?}").into());
          return;
        }
      };
      let (_write, mut read) = ws.split();
      let mut last_epoch: Option<u32> = None;

      while let Some(Ok(Message::Bytes(b))) = read.next().await {
        let Ok(s) = postcard::from_bytes::<Snapshot>(&b) else {
          continue;
        };

        // server restarted the sim: drop old candles and reload histor
        if last_epoch.is_some_and(|e| e != s.epoch) {
          if let Some(c) = chart.borrow_mut().as_mut() {
            c.reset();
          }
          if let Some(h) = fetch_history().await {
            if let Some(c) = chart.borrow_mut().as_mut() {
              c.load_history(h);
            }
          }
        }
        last_epoch = Some(s.epoch);

        if let Some(c) = chart.borrow_mut().as_mut() {
          c.apply_updates(&s.candles);
        }
        if s.seq % 6 == 0 {
          *axis_tick.write() += 1; // DOM axis labels at ~10 Hz, not 60
        }
        snap.set(s)
      }
    }
  });

  rsx! {
    document::Stylesheet{href: MAIN_CSS}
    div {style: "display:grid;grid-template-columns:2fr 1fr;gap:12px;",
      div {
        CandleChart {}
        DepthChart {snap}
      }
      Stats {snap}
     }
  }
}

#[component]
fn Stats(snap: Signal<Snapshot>) -> Element {
  let s = snap.read();
  let spread = match (s.bids.first(), s.asks.first()) {
    (Some(b), Some(a)) => Some(a.0 as i64 - b.0 as i64),
    _ => None,
  };
  rsx! {div { "t = {s.sim_time_s:.2}s  spread = {spread:?} ticks" }}
}

#[component]
fn DepthChart(snap: Signal<Snapshot>) -> Element {
  let s = snap.read();
  // cumulative depth as ONE svg path per side: cheap to diff
  let path = |levels: &[(u32, u64)], sign: f64| {
    let mut cum = 0u64;
    let mut d = String::new();
    for (i, (p, q)) in levels.iter().enumerate() {
      cum += q;
      d.push_str(&format!(
        "{}{},{} ",
        if i == 0 { "M" } else { "L" },
        *p as f64 * sign,
        -(cum as f64)
      ))
    }
    d
  };
  let bid_d = path(&s.bids, 1.0);
  let ask_d = path(&s.asks, 1.0);
  let mid = s.bids.first().map(|b| b.0).unwrap_or(0) as f64;
  rsx! {
      svg {width: "100%", height: "320", view_box: "{mid - 30.0} -3000 60 3000", preserve_aspect_ratio: "none",
        path {d: "{bid_d}", fill: "none", stroke: "#2ecc71", stroke_width: "0.3"}
        path {d: "{ask_d}", fill: "none", stroke: "#e74c3c", stroke_width: "0.3"}
    }
  }
}
