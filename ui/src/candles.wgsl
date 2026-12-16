struct U {
  x_range: vec2<f32>, // visible window in candle-slot units
  y_range: vec2<f32>, // visible window in ticks
  px: vec2<f32>, // canvas size in physical pixels
  body_frac: f32, // body width as a fraction of one slot
  wick_px: f32,
  up: vec4<f32>,
  down: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: U;

struct In {
  @location(0) x: f32,
  @location(1) ohlc: vec4<f32>,
  @builtin(vertex_index) vi: u32,
};
struct Out {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
};


// data -> device pixels, origin top-left
fn px_x(x: f32) -> f32 { return (x - u.x_range.x) / (u.x_range.y - u.x_range.x) * u.px.x;}
fn px_y(y: f32) -> f32 { return (1.0 - (y - u.y_range.x) / (u.y_range.y - u.y_range.x)) * u.px.y;}

@vertex
fn vs(in: In) -> Out {
  var corner = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
  );
  let c = corner[in.vi % 6u];
  let is_wick = in.vi >= 6u;

  let o = in.ohlc.x;
  let h = in.ohlc.y;
  let l = in.ohlc.z;
  let cl = in.ohlc.w;

  let hi = select(max(o, cl), h, is_wick);
  let lo = select(min(o, cl), l, is_wick);

  // vertical: both edges on whole pixels, at least 1px tall
  let y_top = round(px_y(hi));
  var y_bot = round(px_y(lo));
  if (y_bot - y_top < 1.0) { y_bot = y_top + 1.0; }

  // horizontal: whole-pixels widths, wick parity matches body so it stays centered
  let slot_px = u.px.x / (u.x_range.y - u.x_range.x);
  let body_w = max(round(u.body_frac * slot_px), 1.0); // never thinner than 1 px
  var wick_w = min(max(round(u.wick_px), 1.0), body_w);
  if (abs(fract(wick_w * 0.5) - fract(body_w * 0.5)) > 0.25) {
    wick_w = select(wick_w + 1.0, wick_w - 1.0, wick_w > 1.0);
  }
  let w = select(body_w, wick_w, is_wick);
  let left = round(px_x(in.x + 0.5) - 0.5 * w);

  let x_px = mix(left, left + w, c.x);
  let y_px = mix(y_bot, y_top, c.y);

  var result: Out;
  result.pos = vec4<f32>(x_px / u.px.x * 2.0 - 1.0, 1.0 - y_px / u.px.y * 2.0, 0.0, 1.0);
  result.color = select(u.down, u.up, cl >= o);
  return result;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> { return in.color; }
