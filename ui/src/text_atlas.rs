use wasm_bindgen::JsCast;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement};

const CHARS: &str = "0123456789:.-+%()OpenHighLowCsalVum";

/// Monospace glyph strip, one cell per character, plus one solid-white cell at the end.
pub struct Atlas {
  pub cell_w: f32,
  pub cell_h: f32,
  pub advance: f32,
  pub width: u32,
  pub height: u32,
  pub pixels: Vec<u8>, // R8 coverage
}

impl Atlas {
  pub fn build(dpr: f64) -> Result<Self, String> {
    let err = |e: wasm_bindgen::JsValue| format!("{e:?}");
    let canvas = web_sys::window()
      .and_then(|w| w.document())
      .ok_or("no document")?
      .create_element("canvas")
      .map_err(err)?
      .dyn_into::<HtmlCanvasElement>()
      .map_err(|_| "not a canvas")?;
    let ctx = canvas
      .get_context("2d")
      .map_err(err)?
      .ok_or("no 2d context")?
      .dyn_into::<CanvasRenderingContext2d>()
      .map_err(|_| "not a 2d context")?;

    let font_px = (11.0 * dpr).round();
    let font = format!("{font_px}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace");
    ctx.set_font(&font);
    let advance = ctx.measure_text("0").map_err(err)?.width().ceil();
    let cell_w = advance + 2.0; // 1px padding each side
    let cell_h = (font_px * 1.4).ceil();

    let cells = CHARS.chars().count() + 1;
    let (w, h) = ((cell_w as u32) * cells as u32, cell_h as u32);
    canvas.set_width(w); // resizing resets the context state
    canvas.set_height(h);
    ctx.set_font(&font);
    ctx.set_fill_style_str("#fff");
    ctx.set_text_align("left");
    ctx.set_text_baseline("middle");
    for (i, ch) in CHARS.chars().enumerate() {
      let _ = ctx.fill_text(&ch.to_string(), i as f64 * cell_w + 1.0, cell_h / 2.0);
    }
    let rgba = ctx
      .get_image_data(0, 0, w as i32, h as i32)
      .map_err(err)?
      .data()
      .0;
    let mut pixels: Vec<u8> = rgba.chunks_exact(4).map(|p| p[3]).collect();

    // solid white cell (last one)
    let x0 = (cells - 1) * cell_w as usize;
    for y in 0..h as usize {
      for x in x0..w as usize {
        pixels[y * w as usize + x] = 255;
      }
    }

    Ok(Self {
      cell_w: cell_w as f32,
      cell_h: cell_h as f32,
      advance: advance as f32,
      width: w,
      height: h,
      pixels,
    })
  }

  pub fn glyph_uv(&self, ch: char) -> Option<[f32; 4]> {
    let i = CHARS.chars().position(|c| c == ch)? as f32;
    let n = (CHARS.chars().count() + 1) as f32;
    Some([i / n, 0.0, (i + 1.0) / n, 1.0])
  }

  /// A zero-size UV at the centre of the white cell: every sample returns 1.0.
  pub fn white_uv(&self) -> [f32; 4] {
    let n = (CHARS.chars().count() + 1) as f32;
    let u = (n - 0.5) / n;
    [u, 0.5, u, 0.5]
  }
}
