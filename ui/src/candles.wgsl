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

fn ndc_x(x: f32) -> f32 { return (x - u.x_range.x) / (u.x_range.y - u.x_range.x) * 2.0 - 1.0;}
fn ndc_y(y: f32) -> f32 { return (y - u.y_range.x) / (u.y_range.y - u.y_range.x) * 2.0 - 1.0;}

@vertex
fn vs(in: In) -> Out {
  var corner = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
  );
  let c = corner[in.vi % 6u];
  let is_wick = in.vi >= 6u;

  let o = in.ohlc.x; let h = in.ohlc.y; let l = in.ohlc.z; let cl = in.ohlc.w;

  // vertical extent: wick = low..high, body = open..close (at least 1px tall)
  var bot = select(min(o, cl), l, is_wick);
  var top = select(max(o, cl), h, is_wick);
  let price_per_px = (u.y_range.y - u.y_range.x) / u.px.y;
  if (top - bot < price_per_px) {
    let m = 0.5 * (top + bot);
    bot = m - 0.5 * price_per_px;
    top = m + 0.5 * price_per_px;
  }

  // horizontal extent: half width in NDC (full NDC width = 2 = px.x pixels)
  let slot_ndc = 2.0 / (u.x_range.y - u.x_range.x);
  let body_hw = max(0.5 * u.body_frac * slot_ndc, 1.0 / u.px.x); // never thinner than 1 px
  let hw = select(body_hw, u.wick_px / u.px.x, is_wick);
  let cx = ndc_x(in.x + 0.5);

  var o_: Out;
  o_.pos = vec4<f32>(mix(cx - hw, cx + hw, c.x), mix(ndc_y(bot), ndc_y(top), c.y), 0.0, 1.0);
  o_.color = select(u.down, u.up, cl >= o);
  return o_;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> { return in.color; }
