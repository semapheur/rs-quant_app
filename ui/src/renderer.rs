use bytemuck::{Pod, Zeroable};
use std::{mem::size_of, ops::Range};
use wgpu::CurrentSurfaceTexture;

use crate::axes::{self, Extras, GUTTER_BOTTOM, GUTTER_RIGHT};
use crate::text_atlas::Atlas;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Instance {
  pub x: f32,
  pub ohlc: [f32; 4],
} // 20 bytes
const STRIDE: u64 = size_of::<Instance>() as u64;

/// One textured/solid rectangle for the overlay pipeline (device px, origin top-left).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Quad {
  pub rect: [f32; 4],
  pub uv: [f32; 4],
  pub color: [f32; 4],
} // 48 bytes
const QUAD_STRIDE: u64 = size_of::<Quad>() as u64;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
  x_range: [f32; 2],
  y_range: [f32; 2],
  px: [f32; 2],
  body_frac: f32,
  wick_px: f32,
  up: [f32; 4],
  down: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OverlayUniforms {
  canvas: [f32; 2],
  _pad: [f32; 2],
}

pub struct View {
  pub x_min: f64,
  pub x_max: f64,
  pub y_min: f64,
  pub y_max: f64,
}

pub struct Renderer {
  canvas: web_sys::HtmlCanvasElement,
  surface: wgpu::Surface<'static>,
  device: wgpu::Device,
  queue: wgpu::Queue,
  config: wgpu::SurfaceConfiguration,
  // candles
  pipeline: wgpu::RenderPipeline,
  uniform_buf: wgpu::Buffer,
  bind_group: wgpu::BindGroup,
  inst_buf: wgpu::Buffer,
  inst_cap: usize,
  // overlay (grid, axes, text)
  overlay_pipeline: wgpu::RenderPipeline,
  overlay_bgl: wgpu::BindGroupLayout,
  overlay_ubuf: wgpu::Buffer,
  overlay_bg: wgpu::BindGroup,
  sampler: wgpu::Sampler,
  quad_buf: wgpu::Buffer,
  quad_cap: usize,
  atlas: Atlas,
  dpr: f64,
}

pub fn device_pixel_ratio() -> f64 {
  web_sys::window().map_or(1.0, |w| w.device_pixel_ratio())
}

/// Backing-store size, in device pixels, that exactly covers the element on screen.
pub fn device_size(el: &web_sys::HtmlCanvasElement) -> (u32, u32) {
  let dpr = device_pixel_ratio();
  let rect = el.get_bounding_client_rect();
  let width = (rect.right() * dpr).round() - (rect.left() * dpr).round();
  let height = (rect.bottom() * dpr).round() - (rect.top() * dpr).round();
  ((width as u32).max(1), (height as u32).max(1))
}

impl Renderer {
  pub async fn new(canvas: web_sys::HtmlCanvasElement) -> Result<Self, String> {
    let (w, h) = device_size(&canvas);
    canvas.set_width(w);
    canvas.set_height(h);
    let canvas_handle = canvas.clone();

    let instance = wgpu::Instance::default();
    let surface = instance
      .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
      .map_err(|e| e.to_string())?;
    let adapter = instance
      .request_adapter(&wgpu::RequestAdapterOptions {
        compatible_surface: Some(&surface),
        ..Default::default()
      })
      .await
      .map_err(|e| e.to_string())?;
    web_sys::console::log_1(&format!("wgpu backend: {:?}", adapter.get_info().backend).into());

    let (device, queue) = adapter
      .request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits::downlevel_webgl2_defaults()
          .using_resolution(adapter.limits()),
        ..Default::default()
      })
      .await
      .map_err(|e| e.to_string())?;

    let capabilities = surface.get_capabilities(&adapter);
    // non-sRGB so the hex colours show up as written
    let format = capabilities
      .formats
      .iter()
      .copied()
      .find(|f| {
        matches!(
          f,
          wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
        )
      })
      .unwrap_or(capabilities.formats[0]);
    let mut config = surface
      .get_default_config(&adapter, w, h)
      .ok_or_else(|| "surface is not supported by this adapter".to_string())?;
    config.format = format;
    config.present_mode = wgpu::PresentMode::Fifo;
    surface.configure(&device, &config); // opaque: we paint our own background

    // ---------- candle pipeline (unchanged) ----------
    let shader = device.create_shader_module(wgpu::include_wgsl!("candles.wgsl"));
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: None,
      entries: &[wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
          ty: wgpu::BufferBindingType::Uniform,
          has_dynamic_offset: false,
          min_binding_size: None,
        },
        count: None,
      }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
      label: None,
      bind_group_layouts: &[Some(&bgl)],
      immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some("candles"),
      layout: Some(&layout),
      vertex: wgpu::VertexState {
        module: &shader,
        entry_point: Some("vs"),
        compilation_options: Default::default(),
        buffers: &[Some(wgpu::VertexBufferLayout {
          array_stride: STRIDE,
          step_mode: wgpu::VertexStepMode::Instance,
          attributes: &wgpu::vertex_attr_array![0 => Float32, 1 => Float32x4],
        })],
      },
      fragment: Some(wgpu::FragmentState {
        module: &shader,
        entry_point: Some("fs"),
        compilation_options: Default::default(),
        targets: &[Some(wgpu::ColorTargetState {
          format,
          blend: Some(wgpu::BlendState::ALPHA_BLENDING),
          write_mask: wgpu::ColorWrites::ALL,
        })],
      }),
      primitive: wgpu::PrimitiveState::default(),
      depth_stencil: None,
      multisample: wgpu::MultisampleState::default(),
      multiview_mask: None,
      cache: None,
    });
    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("uniforms"),
      size: size_of::<Uniforms>() as u64,
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: None,
      layout: &bgl,
      entries: &[wgpu::BindGroupEntry {
        binding: 0,
        resource: uniform_buf.as_entire_binding(),
      }],
    });
    let inst_cap = 1024;
    let inst_buf = Self::make_inst_buf(&device, inst_cap);

    // ---------- overlay pipeline ----------
    let oshader = device.create_shader_module(wgpu::include_wgsl!("candles_overlay.wgsl"));
    let overlay_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("overlay"),
      entries: &[
        wgpu::BindGroupLayoutEntry {
          binding: 0,
          visibility: wgpu::ShaderStages::VERTEX,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 1,
          visibility: wgpu::ShaderStages::FRAGMENT,
          ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 2,
          visibility: wgpu::ShaderStages::FRAGMENT,
          ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
          count: None,
        },
      ],
    });
    let olayout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
      label: None,
      bind_group_layouts: &[Some(&overlay_bgl)],
      immediate_size: 0,
    });
    let overlay_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some("overlay"),
      layout: Some(&olayout),
      vertex: wgpu::VertexState {
        module: &oshader,
        entry_point: Some("vs"),
        compilation_options: Default::default(),
        buffers: &[Some(wgpu::VertexBufferLayout {
          array_stride: QUAD_STRIDE,
          step_mode: wgpu::VertexStepMode::Instance,
          attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4],
        })],
      },
      fragment: Some(wgpu::FragmentState {
        module: &oshader,
        entry_point: Some("fs"),
        compilation_options: Default::default(),
        targets: &[Some(wgpu::ColorTargetState {
          format,
          blend: Some(wgpu::BlendState::ALPHA_BLENDING),
          write_mask: wgpu::ColorWrites::ALL,
        })],
      }),
      primitive: wgpu::PrimitiveState::default(),
      depth_stencil: None,
      multisample: wgpu::MultisampleState::default(),
      multiview_mask: None,
      cache: None,
    });
    let overlay_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("overlay uniforms"),
      size: size_of::<OverlayUniforms>() as u64,
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
      mag_filter: wgpu::FilterMode::Nearest,
      min_filter: wgpu::FilterMode::Nearest,
      ..Default::default()
    });
    let dpr = device_pixel_ratio();
    let atlas = Atlas::build(dpr)?;
    let overlay_bg = Self::make_overlay_bg(
      &device,
      &queue,
      &overlay_bgl,
      &overlay_ubuf,
      &sampler,
      &atlas,
    );
    let quad_cap = 1024;
    let quad_buf = Self::make_quad_buf(&device, quad_cap);

    Ok(Self {
      canvas: canvas_handle,
      surface,
      device,
      queue,
      config,
      pipeline,
      uniform_buf,
      bind_group,
      inst_buf,
      inst_cap,
      overlay_pipeline,
      overlay_bgl,
      overlay_ubuf,
      overlay_bg,
      sampler,
      quad_buf,
      quad_cap,
      atlas,
      dpr,
    })
  }

  fn make_inst_buf(device: &wgpu::Device, cap: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("instances"),
      size: cap as u64 * STRIDE,
      usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    })
  }

  fn make_quad_buf(device: &wgpu::Device, cap: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("quads"),
      size: cap as u64 * QUAD_STRIDE,
      usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    })
  }

  fn make_overlay_bg(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bgl: &wgpu::BindGroupLayout,
    ubuf: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    atlas: &Atlas,
  ) -> wgpu::BindGroup {
    let size = wgpu::Extent3d {
      width: atlas.width,
      height: atlas.height,
      depth_or_array_layers: 1,
    };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
      label: Some("glyph atlas"),
      size,
      mip_level_count: 1,
      sample_count: 1,
      dimension: wgpu::TextureDimension::D2,
      format: wgpu::TextureFormat::R8Unorm,
      usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
      view_formats: &[],
      texture_binding_view_dimension: None,
    });
    queue.write_texture(
      wgpu::TexelCopyTextureInfo {
        texture: &tex,
        mip_level: 0,
        origin: wgpu::Origin3d::ZERO,
        aspect: wgpu::TextureAspect::All,
      },
      &atlas.pixels,
      wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(atlas.width),
        rows_per_image: Some(atlas.height),
      },
      size,
    );
    let view = tex.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("overlay"),
      layout: bgl,
      entries: &[
        wgpu::BindGroupEntry {
          binding: 0,
          resource: ubuf.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
          binding: 1,
          resource: wgpu::BindingResource::TextureView(&view),
        },
        wgpu::BindGroupEntry {
          binding: 2,
          resource: wgpu::BindingResource::Sampler(sampler),
        },
      ],
    })
  }

  /// CSS-pixel width of the *plot* (canvas minus the right gutter), for mouse -> fraction maths.
  pub fn css_width(&self) -> f64 {
    (self.canvas.get_bounding_client_rect().width() - GUTTER_RIGHT).max(1.0)
  }

  /// Plot (candle area) size in device pixels. Its top-left is the canvas origin.
  pub fn size_px(&self) -> (u32, u32) {
    let dpr = device_pixel_ratio();
    let gr = (GUTTER_RIGHT * dpr).round() as u32;
    let gb = (GUTTER_BOTTOM * dpr).round() as u32;
    (
      self.config.width.saturating_sub(gr).max(1),
      self.config.height.saturating_sub(gb).max(1),
    )
  }

  pub fn fit_to_canvas(&mut self) {
    let rect = self.canvas.get_bounding_client_rect();
    if rect.width() < 1.0 || rect.height() < 1.0 {
      return; // hidden: resized again when it is shown
    }
    let (w, h) = device_size(&self.canvas);
    if w != self.config.width || h != self.config.height {
      self.canvas.set_width(w);
      self.canvas.set_height(h);
      self.config.width = w;
      self.config.height = h;
      self.surface.configure(&self.device, &self.config);
    }
  }

  /// Mirror `all` to the GPU. Only `all[dirty_from..]` is re-uploaded unless the buffer must grow.
  pub fn sync(&mut self, all: &[Instance], dirty_from: usize) {
    let mut from = dirty_from.min(all.len());
    if all.len() > self.inst_cap {
      self.inst_cap = (all.len() * 2).max(1024);
      self.inst_buf = Self::make_inst_buf(&self.device, self.inst_cap);
      from = 0;
    }
    if from < all.len() {
      self.queue.write_buffer(
        &self.inst_buf,
        from as u64 * STRIDE,
        bytemuck::cast_slice(&all[from..]),
      );
    }
  }

  fn draw_quads(&self, pass: &mut wgpu::RenderPass<'_>, r: Range<usize>) {
    if r.is_empty() {
      return;
    }
    pass.set_pipeline(&self.overlay_pipeline);
    pass.set_bind_group(0, &self.overlay_bg, &[]);
    pass.set_vertex_buffer(
      0,
      self
        .quad_buf
        .slice(r.start as u64 * QUAD_STRIDE..r.end as u64 * QUAD_STRIDE),
    );
    pass.draw(0..6, 0..(r.end - r.start) as u32);
  }

  /// `vis` = instance index range inside the viewport (from a partition_point on the CPU mirror).
  pub fn render(
    &mut self,
    v: &View,
    vis: Range<usize>,
    interval_us: u64,
    origin: u64,
    extras: &Extras,
  ) {
    // DPR changed (browser zoom / moved monitor): rebuild glyphs at the new size
    let dpr = device_pixel_ratio();
    if (dpr - self.dpr).abs() > 1e-6 {
      if let Ok(a) = Atlas::build(dpr) {
        self.overlay_bg = Self::make_overlay_bg(
          &self.device,
          &self.queue,
          &self.overlay_bgl,
          &self.overlay_ubuf,
          &self.sampler,
          &a,
        );
        self.atlas = a;
      }
      self.dpr = dpr;
    }

    let (cw, ch) = (self.config.width, self.config.height);
    let (pw, ph) = self.size_px();

    // candle uniforms: px is the PLOT size because the viewport below maps NDC onto the plot
    let u = Uniforms {
      x_range: [v.x_min as f32, v.x_max as f32],
      y_range: [v.y_min as f32, v.y_max as f32],
      px: [pw as f32, ph as f32],
      body_frac: 0.8,
      wick_px: dpr.round().max(1.0) as f32,
      up: [0.18, 0.80, 0.44, 1.0],
      down: [0.91, 0.30, 0.24, 1.0],
    };
    self
      .queue
      .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    let ou = OverlayUniforms {
      canvas: [cw as f32, ch as f32],
      _pad: [0.0; 2],
    };
    self
      .queue
      .write_buffer(&self.overlay_ubuf, 0, bytemuck::bytes_of(&ou));

    // grid first, then axes+labels, in one buffer
    let (grid, over) = axes::build(
      v,
      (pw, ph),
      (cw, ch),
      interval_us,
      origin,
      &self.atlas,
      dpr,
      extras,
    );
    let n_grid = grid.len();
    let mut quads = grid;
    quads.extend(over);
    if quads.len() > self.quad_cap {
      self.quad_cap = (quads.len() * 2).max(1024);
      self.quad_buf = Self::make_quad_buf(&self.device, self.quad_cap);
    }
    if !quads.is_empty() {
      self
        .queue
        .write_buffer(&self.quad_buf, 0, bytemuck::cast_slice(&quads));
    }

    let frame = match self.surface.get_current_texture() {
      CurrentSurfaceTexture::Success(f) | CurrentSurfaceTexture::Suboptimal(f) => f,
      CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
        self.surface.configure(&self.device, &self.config);
        return;
      }
      _ => return,
    };
    let view = frame.texture.create_view(&Default::default());
    let mut encoder = self.device.create_command_encoder(&Default::default());
    {
      let bg = axes::BG;
      let clear = wgpu::Color {
        r: bg[0] as f64,
        g: bg[1] as f64,
        b: bg[2] as f64,
        a: 1.0,
      };
      let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
          view: &view,
          depth_slice: None,
          resolve_target: None,
          ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(clear),
            store: wgpu::StoreOp::Store,
          },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
      });

      // 1. grid (full-canvas coordinates; it only covers the plot area)
      self.draw_quads(&mut pass, 0..n_grid);

      // 2. candles, confined to the plot rectangle
      if !vis.is_empty() {
        pass.set_viewport(0.0, 0.0, pw as f32, ph as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, pw, ph);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        // Slice the buffer instead of using first_instance: WebGL2 has no base-instance support.
        pass.set_vertex_buffer(
          0,
          self
            .inst_buf
            .slice(vis.start as u64 * STRIDE..vis.end as u64 * STRIDE),
        );
        pass.draw(0..12, 0..(vis.end - vis.start) as u32);
        pass.set_viewport(0.0, 0.0, cw as f32, ch as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, cw, ch);
      }

      // 3. axis lines, ticks and labels on top
      self.draw_quads(&mut pass, n_grid..quads.len());
    }
    self.queue.submit([encoder.finish()]);
    self.queue.present(frame);
  }
}
