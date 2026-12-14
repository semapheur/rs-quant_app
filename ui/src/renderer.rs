use bytemuck::{Pod, Zeroable};
use std::mem::size_of;
use wgpu::CurrentSurfaceTexture;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Instance {
  pub x: f32,
  pub ohlc: [f32; 4],
} // 20 bytes
const STRIDE: u64 = size_of::<Instance>() as u64;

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
  pipeline: wgpu::RenderPipeline,
  uniform_buf: wgpu::Buffer,
  bind_group: wgpu::BindGroup,
  inst_buf: wgpu::Buffer,
  inst_cap: usize,
}

fn physical_size(canvas: &web_sys::HtmlCanvasElement) -> (u32, u32) {
  let dpr = web_sys::window().map_or(1.0, |w| w.device_pixel_ratio());
  let w = (canvas.client_width() as f64 * dpr).round() as u32;
  let h = (canvas.client_height() as f64 * dpr).round() as u32;
  (w.max(1), h.max(1))
}

impl Renderer {
  pub async fn new(canvas: web_sys::HtmlCanvasElement) -> Result<Self, String> {
    let (w, h) = physical_size(&canvas);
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
    // non-sRGB so the hex colours below show up as written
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
    surface.configure(&device, &config);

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

  /// CSS-pixel width of the canvas (for converting mouse positions to fractions).
  pub fn css_width(&self) -> f64 {
    self.canvas.client_width() as f64
  }

  pub fn fit_to_canvas(&mut self) {
    let (w, h) = physical_size(&self.canvas);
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

  /// `vis` = instance index range inside the viewport (from a partition_point on the CPU mirror).
  pub fn render(&mut self, v: &View, vis: std::ops::Range<usize>) {
    let u = Uniforms {
      x_range: [v.x_min as f32, v.x_max as f32],
      y_range: [v.y_min as f32, v.y_max as f32],
      px: [self.config.width as f32, self.config.height as f32],
      body_frac: 0.8,
      wick_px: 1.0,
      up: [0.18, 0.80, 0.44, 1.0],
      down: [0.91, 0.30, 0.24, 1.0],
    };
    self
      .queue
      .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));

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
      let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
          view: &view,
          depth_slice: None,
          resolve_target: None,
          ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color {
              r: 0.07,
              g: 0.08,
              b: 0.10,
              a: 1.0,
            }),
            store: wgpu::StoreOp::Store,
          },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
      });
      if !vis.is_empty() {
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
      }
    }
    self.queue.submit([encoder.finish()]);
    self.queue.present(frame);
  }
}
