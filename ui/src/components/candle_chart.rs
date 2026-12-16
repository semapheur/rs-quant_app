use dioxus::{
  html::{InteractionElementOffset, InteractionLocation},
  prelude::*,
};
use dioxus_style::{inject_styles, scoped_style};
use std::{cell::Cell, rc::Rc};
use wasm_bindgen::JsCast;
use web_sys::HtmlCanvasElement;

use crate::candle_chart_control::{fetch_history, ChartCell, ChartControl};
use crate::renderer::Renderer;
use crate::resize::ResizeHandle;

fn canvas_by_id(id: &str) -> Option<HtmlCanvasElement> {
  web_sys::window()?
    .document()?
    .get_element_by_id(id)?
    .dyn_into::<HtmlCanvasElement>()
    .ok()
}

#[component]
pub fn CandleChart() -> Element {
  const CANVAS_ID: &str = "candles";

  let chart: ChartCell = use_context(); // provided once in App via use_context_provider
  let mut interval_txt = use_signal(|| "1s".to_string());
  let mut status = use_signal(String::new);
  let mut show_vol = use_signal(|| true);
  let mut show_depth = use_signal(|| true);
  let mut show_tip = use_signal(|| true);
  let drag = use_hook(|| Rc::new(Cell::new(None::<f64>))); // last mouse x while dragging

  use_effect({
    let chart = chart.clone();
    move || {
      let chart = chart.clone();
      spawn(async move {
        let Some(canvas) = canvas_by_id(CANVAS_ID) else {
          status.set("canvas not found".into());
          return;
        };
        let renderer = match Renderer::new(canvas.clone()).await {
          Ok(r) => r,
          Err(e) => {
            status.set(format!("GPU init failed: {e}"));
            return;
          }
        };
        *chart.borrow_mut() = Some(ChartControl::new(renderer));

        let targets: [web_sys::Element; 1] = [canvas.into()];
        match ResizeHandle::new(Rc::downgrade(&chart), &targets) {
          Ok(h) => {
            if let Some(c) = chart.borrow_mut().as_mut() {
              c.keep_alive(h);
            }
          }
          Err(e) => status.set(format!("resize observer failed: {e}")),
        }

        if let Some(h) = fetch_history().await {
          if let Some(c) = chart.borrow_mut().as_mut() {
            c.load_history(h)
          }
        }
      });
    }
  });

  let valid = lob_proto::parse_interval(&interval_txt()).is_some();
  let border = if valid { "#444" } else { "#e74c3c" };

  let css = scoped_style!(
    "
    .candle-chart-wrapper {
      height: 100%;
      min-height: 0;
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
    }

    .candle-chart-toolbar {
      display: flex;
      align-items: center;
      gap: var(--size-sm);
      padding: var(--size-sm);
      border-bottom: 1px solid #333;
    }

    .candle-chart-main {
      position: relative;
      min-height: 0;
      overflow: hidden;
    }

    .candle-chart {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      display: block;
      touch-action: none;
      cursor: crosshair;
    }
  "
  );

  rsx! {
    style { dangerous_inner_html: "{inject_styles()}" }
    div {
      "data-scope": "{css}",
      class: "{css}_candle-chart-wrapper",

      div {
        "data-scope": "{css}",
        class: "{css}_candle-chart-toolbar",
        label { "Interval" }
        input {
          style: "width:10rem;border:1px solid {border};",
          value: "{interval_txt}",
          oninput: {
            let chart = chart.clone();
            move |e| {
              interval_txt.set(e.value());
              if let Some(us) = lob_proto::parse_interval(&e.value()) {
                if let Some(c) = chart.borrow_mut().as_mut() {
                  c.set_interval(us);
                }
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
            }
          },
          "Live"
        }
        label {
          input {
            r#type: "checkbox",
            checked: show_vol(),
            onchange: {
              let chart = chart.clone();
              move |e| {
                show_vol.set(e.checked());
                if let Some(c) = chart.borrow_mut().as_mut() {
                  c.show_volume = e.checked();
                  c.redraw();
                }
              }
            },
          }
        " Volume"
        }
        label {
          input {
            r#type: "checkbox",
            checked: show_depth(),
            onchange: {
              let chart = chart.clone();
              move |e| {
                show_depth.set(e.checked());
                if let Some(c) = chart.borrow_mut().as_mut() {
                  c.show_depth = e.checked();
                  c.redraw();
                }
              }
            },
          }
          " Depth"
        }
        label {
          input {
            r#type: "checkbox",
            checked: show_tip(),
            onchange: {
              let chart = chart.clone();
              move |e| {
                show_tip.set(e.checked());
                if let Some(c) = chart.borrow_mut().as_mut() {
                  c.show_tooltip = e.checked();
                  c.redraw();
                }
              }
            },
          }
          " Tooltip"
        }
        span { style: "color:#e74c3c;", "{status}" }
      }

      div {
        "data-scope": "{css}",
        class: "{css}_candle-chart-main",
        canvas {
          id: CANVAS_ID,
          "data-scope": "{css}",
          class: "{css}_candle-chart",
          onwheel: {
            let chart = chart.clone();
            move |e| {
              e.prevent_default();
              let dy = e.delta().strip_units().y;
              let x = e.element_coordinates().x;
              if let Some(c) = chart.borrow_mut().as_mut() {
                let w = c.css_width().max(1.0);
                c.zoom_x((dy * 0.001).exp(), (x / w).clamp(0.0, 1.0));
                c.redraw();
              }
            }
          },
          onmousedown: {
            let drag = drag.clone();
            move |e| drag.set(Some(e.client_coordinates().x))
          },
          onmousemove: {
            let (chart, drag) = (chart.clone(), drag.clone());
            move |e| {
              let p = e.element_coordinates();
              let mut guard = chart.borrow_mut();
              let Some(c) = guard.as_mut() else { return };
              if let Some(last) = drag.get() {
                let x = e.client_coordinates().x;
                drag.set(Some(x));
                let w = c.css_width().max(1.0);
                c.pan_x(-(x - last) / w);
              }
              c.set_cursor(Some((p.x, p.y))); // also redraws
            }
          },
          onmouseup: {
            let drag = drag.clone();
            move |_| drag.set(None)
          },
          onmouseleave: {
            let (chart, drag) = (chart.clone(), drag.clone());
            move |_| {
              drag.set(None);
              if let Some(c) = chart.borrow_mut().as_mut() {
                c.set_cursor(None);
              }
            }
          },
        }
      }
    }
  }
}
