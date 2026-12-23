mod axes;
mod candle_chart_control;
mod components;
mod renderer;
mod resize;
mod text_atlas;

use dioxus::prelude::*;
use futures::{SinkExt, StreamExt};
use gloo_net::websocket::{futures::WebSocket, Message};
use lob_proto::{Control, Snapshot};

use candle_chart_control::{fetch_history, ChartCell};
use components::candle_chart::CandleChart;
use components::lob_control_panel::ControlPanel;
use components::lob_ml_lab::Lab;

use crate::components::stylized_facts::StylizedFacts;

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
  let mut tab = use_signal(|| false); // true = Models
  let mut snap = use_signal(Snapshot::default);
  let chart: ChartCell = use_context_provider(|| ChartCell::default());

  // One task owns the socket: it reads snapshots and writes Controls queued by the UI. Children send with `use_coroutine_handle::<Control>()`.
  use_coroutine(move |ctl_rx: UnboundedReceiver<Control>| {
    let chart = chart.clone();
    async move {
      let ws = match WebSocket::open(&ws_url()) {
        Ok(w) => w,
        Err(e) => {
          web_sys::console::error_1(&format!("ws open: {e:?}").into());
          return;
        }
      };
      let (mut write, read) = ws.split();
      let mut read = read.fuse();
      let mut ctl_rx = ctl_rx.fuse();
      let mut last_epoch: Option<u32> = None;

      loop {
        futures::select! {
          msg = read.next() => {
            let b = match msg {
              Some(Ok(Message::Bytes(b))) => b,
              Some(Ok(_)) => continue,
              _ => break,
            };
            let Ok(s) = postcard::from_bytes::<Snapshot>(&b) else { continue };

            // server restarted the sim: drop old candles and reload history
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

            let bids: Vec<(f32, f32)> = s.bids.iter().map(|&(p, q)| (p as f32, q as f32)).collect();
            let asks: Vec<(f32, f32)> = s.asks.iter().map(|&(p, q)| (p as f32, q as f32)).collect();
            if let Some(c) = chart.borrow_mut().as_mut() {
              c.apply_snapshot(&s.candles, bids, asks);
            }
            snap.set(s);
          }
          c = ctl_rx.next() => {
            let Some(c) = c else { break };
            if let Ok(bytes) = postcard::to_allocvec(&c) {
              let _ = write.send(Message::Bytes(bytes)).await;
            }
          }
        }
      }
    }
  });

  rsx! {
    document::Stylesheet { href: MAIN_CSS }
    div { style: "display:flex;flex-direction:column;height:100%;",
      div { style: "display:flex;gap:var(--size-sm);padding:var(--size-sm);",
        button { disabled: !tab(), onclick: move |_| tab.set(false), "Simulator" }
        button { disabled: tab(), onclick: move |_| tab.set(true), "Models" }
      }
      div { style: if tab() { "display:none;" } else { "display:grid;grid-template-columns:2fr 1fr;gap:var(--size-md);flex:1;min-height:0;" },
        div { CandleChart {} }
        div { style: "display:flex;flex-direction:column;gap:var(--size-md);overflow-y:scroll;",
          ControlPanel { snap }
          StylizedFacts { snap }
        }
      }
      if tab() {
        div { style: "flex:1;min-height:0;overflow:auto;", Lab {} }
      }
    }
  }
}
