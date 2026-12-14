use dioxus::{
  html::{InteractionElementOffset, InteractionLocation},
  prelude::*,
};
use dioxus_style::scoped_style;
use std::{cell::Cell, rc::Rc};
use wasm_bindgen::JsCast;

use crate::candle_chart_control::{fetch_history, ChartCell, ChartControl};
use crate::renderer::Renderer;

#[component]
pub fn CandleChart() -> Element {
  let chart: ChartCell = use_context(); // provided once in App via use_context_provider
  let mut axis_tick: Signal<u32> = use_context();
  let mut interval_txt = use_signal(|| "1s".to_string());
  let mut status = use_signal(String::new);
  let drag = use_hook(|| Rc::new(Cell::new(None::<f64>))); // last mouse x while dragging

  use_effect({
    let chart = chart.clone();
    move || {
      let chart = chart.clone();
      spawn(async move {
        let canvas = web_sys::window()
          .and_then(|w| w.document())
          .and_then(|d| d.get_element_by_id("candles"))
          .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok());

        let Some(canvas) = canvas else {
          status.set("canvas not found".into());
          return;
        };
        match Renderer::new(canvas).await {
          Ok(r) => *chart.borrow_mut() = Some(ChartControl::new(r)),
          Err(e) => {
            status.set(format!("GPU init failed: {e}").into());
            return;
          }
        }
        if let Some(h) = fetch_history().await {
          if let Some(c) = chart.borrow_mut().as_mut() {
            c.load_history(h)
          }
        }
        *axis_tick.write() += 1;
      });
    }
  });

  let _ = axis_tick(); // subscribe: labels refresh when the tick changes
  let labels = chart.borrow().as_ref().map(|c| c.axis_labels());
  let (price_labels, time_labels) = labels.unwrap_or_default();
  let valid = lob_proto::parse_interval(&interval_txt()).is_some();
  let border = if valid { "#444" } else { "#e74c3" };

  let css = scoped_style!(
    "
    .candle-chart-wrapper {
      display: flex;
      gap: var(--size-sm);
      align-items: center;
    }

    .candle-chart {
      width: 100%;
      height: 100%;
      display: block;
      touch-action: none;
    }

    .candle-chart-labels {
      position: absolute;
      inset: 0;
      pointer-events: none;
      color: #9aa4b2;
    }

    .candle-chart-price-label {
      position: absolute;
      right: var(--size-sm);
      bottom: {l.pct}%;
      transform: translateY(50%);
    }

    .candle-chart-time-label {
      position: absolute;
      bottom: var(--size-sm);
      left: {l.pct}%;
      transform: translateX(-50%);
  "
  );

  rsx! {
    div {
      "data-scope": "{css}",
      class: "{css}_candle-chart-wrapper",
      label { "Interval" }
      input {
        style: "width:10rem;border:1px solid {border};",
        value: "{interval_txt}",
        oninput: {
          let chart = chart.clone();
          move |e| {
            interval_txt.set(e.value());
            if let Some(us) = lob_proto::parse_interval(&e.value()) {
              if let Some(c) = chart.borrow_mut().as_mut() { c.set_interval(us);}
              *axis_tick.write() += 1
            }
          }
        }
      }
      button {
        onclick: {
          let chart = chart.clone();
          move |_| {
            if let Some(c) = chart.borrow_mut().as_mut() {
              c.follow = true;
              c.redraw();
            }
            *axis_tick.write() += 1;
          }
        },
        "Live"
      }
      span {style: "color:#e74c3c;", "{status}"}
    }
    div {
      style: "position:relative;height:480px",
      canvas {
        id: "candles",
        "data-scope": "{css}",
        class: "{css}_candle-chart",
        onwheel: {
          let chart = chart.clone();
          move |e| {
            e.prevent_default();
            let dy = e.delta().strip_units().y; // zoom around the cursor
            let x = e.element_coordinates().x;
            if let Some(c) = chart.borrow_mut().as_mut() {
              let w = c.css_width().max(1.0);
              c.zoom_x((dy * 0.001).exp(), (x/w).clamp(0.0, 1.0));
              c.redraw();
            }
            *axis_tick.write() += 1;
          }
        },
        onmousedown: {
          let drag = drag.clone();
          move |e| drag.set(Some(e.client_coordinates().x))
        },
        onmousemove: {
          let (chart, drag) = (chart.clone(), drag.clone());
          move |e| {
            let Some(last) = drag.get() else { return };
            let x = e.client_coordinates().x;
            drag.set(Some(x));
            if let Some(c) = chart.borrow_mut().as_mut() {
              let w = c.css_width().max(1.0);
              c.pan_x(-(x - last) / w);
              c.redraw();
            }
            *axis_tick.write() += 1;
          }
        },
        onmouseup: {
          let drag = drag.clone();
          move |_| drag.set(None)
        },
        onmouseleave: {
          let drag = drag.clone();
          move |_| drag.set(None)
        }
      }
      div {
        "data-scope": "{css}",
        class: "{css}_candle-chart-labels",
        for l in price_labels {
          div {
            key: "{l.text}",
            "data-scope": "{css}",
            class: "{css}_candle-chart-price-label",
            "{l.text}"
          }
        }
        for l in time_labels {
          div {
            key: "{l.text}",
            "data-scope": "{css}",
            class: "{css}_candle-chart-time-label",
            "{l.text}"
          }
        }
      }
    }
  }
}
