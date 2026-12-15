use dioxus::{
  html::{InteractionElementOffset, InteractionLocation},
  prelude::*,
};
use dioxus_style::{inject_styles, scoped_style};
use std::{cell::Cell, rc::Rc};
use wasm_bindgen::JsCast;
use web_sys::HtmlCanvasElement;

use crate::axes::{Axes, GUTTER_BOTTOM, GUTTER_RIGHT};
use crate::candle_chart_control::{fetch_history, ChartCell, ChartControl};
use crate::renderer::Renderer;
use crate::resize::ResizeHandle;

const PLOT_ID: &str = "candles";
const AXES_ID: &str = "candle-axes";

fn canvas_by_id(id: &str) -> Option<HtmlCanvasElement> {
  web_sys::window()?
    .document()?
    .get_element_by_id(id)?
    .dyn_into::<HtmlCanvasElement>()
    .ok()
}

#[component]
pub fn CandleChart() -> Element {
  let chart: ChartCell = use_context(); // provided once in App via use_context_provider
  let mut interval_txt = use_signal(|| "1s".to_string());
  let mut status = use_signal(String::new);
  let drag = use_hook(|| Rc::new(Cell::new(None::<f64>))); // last mouse x while dragging

  use_effect({
    let chart = chart.clone();
    move || {
      let chart = chart.clone();
      spawn(async move {
        let (Some(plot), Some(axes_canvas)) = (canvas_by_id(PLOT_ID), canvas_by_id(AXES_ID)) else {
          status.set("canvas not found".into());
          return;
        };

        let axes = match Axes::new(axes_canvas.clone()) {
          Ok(a) => a,
          Err(e) => {
            status.set(format!("2D canvas iinit failed: {e}"));
            return;
          }
        };

        let renderer = match Renderer::new(plot.clone()).await {
          Ok(r) => r,
          Err(e) => {
            status.set(format!("GPU init failed: {e}").into());
            return;
          }
        };
        *chart.borrow_mut() = Some(ChartControl::new(renderer, axes));

        // observer is created after the chart is stored
        let targets: [web_sys::Element; 2] = [plot.into(), axes_canvas.into()];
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
  let border = if valid { "#444" } else { "#e74c3" };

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

    .candle-chart-axes {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      display: block;
    }

    .candle-chart-plot {
      position: absolute;
      left: 0;
      top: 0;
    }

    .candle-chart {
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
        span { style: "color:#e74c3c;", "{status}" }
      }

      div {
        "data-scope": "{css}",
        class: "{css}_candle-chart-main",

        // grid, axes and tick labels (2D canvas, under the chart)
        canvas {
          id: AXES_ID,
          "data-scope": "{css}",
          class: "{css}_candle-chart-axes",
        }

        // candles (wgpu canvas, plot area only)
        div {
          "data-scope": "{css}",
          class: "{css}_candle-chart-plot",
          style: "right:{GUTTER_RIGHT}px;bottom:{GUTTER_BOTTOM}px;",
          canvas {
            id: PLOT_ID,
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
                let Some(last) = drag.get() else { return };
                let x = e.client_coordinates().x;
                drag.set(Some(x));
                if let Some(c) = chart.borrow_mut().as_mut() {
                  let w = c.css_width().max(1.0);
                  c.pan_x(-(x - last) / w);
                  c.redraw();
                }
              }
            },
            onmouseup: {
              let drag = drag.clone();
              move |_| drag.set(None)
            },
            onmouseleave: {
              let drag = drag.clone();
              move |_| drag.set(None)
            },
          }
        }
      }
    }
  }
}
