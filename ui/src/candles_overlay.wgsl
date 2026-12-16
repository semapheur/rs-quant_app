struct U { canvas: vec2<f32>, pad: vec2<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct In {
  @location(0) rect: vec4<f32>,  // x, y, w, h in device px, origin top-left
  @location(1) uv: vec4<f32>,    // u0, v0, u1, v1
  @location(2) color: vec4<f32>,
  @builtin(vertex_index) vi: u32,
};
struct Out {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec4<f32>,
};

@vertex
fn vs(in: In) -> Out {
  var corner = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
  );
  let c = corner[in.vi];
  let p = in.rect.xy + c * in.rect.zw;
  var o: Out;
  o.pos = vec4<f32>(p.x / u.canvas.x * 2.0 - 1.0, 1.0 - p.y / u.canvas.y * 2.0, 0.0, 1.0);
  o.uv = mix(in.uv.xy, in.uv.zw, c);
  o.color = in.color;
  return o;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
  let a = textureSample(atlas, samp, in.uv).r;
  return vec4<f32>(in.color.rgb, in.color.a * a);
}
