use std::{cell::RefCell, rc::Weak};

use wasm_bindgen::{closure::Closure, JsCast};
use web_sys::{Element, ResizeObserver};

use crate::candle_chart_control::ChartControl;

pub struct ResizeHandle {
  observer: ResizeObserver,
  _cb: Closure<dyn FnMut()>,
}

impl ResizeHandle {
  pub fn new(
    chart: Weak<RefCell<Option<ChartControl>>>,
    targets: &[Element],
  ) -> Result<Self, String> {
    let callback = Closure::<dyn FnMut()>::new(move || {
      if let Some(cell) = chart.upgrade() {
        if let Ok(mut guard) = cell.try_borrow_mut() {
          if let Some(c) = guard.as_mut() {
            c.resize();
          }
        }
      }
    });
    let observer =
      ResizeObserver::new(callback.as_ref().unchecked_ref()).map_err(|e| format!("{e:?}"))?;
    for t in targets {
      observer.observe(t);
    }
    Ok(Self {
      observer,
      _cb: callback,
    })
  }
}

impl Drop for ResizeHandle {
  fn drop(&mut self) {
    self.observer.disconnect();
  }
}
