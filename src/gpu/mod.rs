//! The GPU behind the renderer: one headless `wgpu` device (Vulkan or DX12 on PC, Metal on macOS) and the compute
//! work that runs on it. Nothing here presents to a window: frames come back as palette indices (ARCHITECTURE.md).

pub(crate) mod scene;

pub(crate) use scene::SceneRenderer;

use std::fmt;
use std::sync::Arc;
use std::sync::mpsc;

const WORKGROUP_SIZE: u32 = 64;
const MAX_WORKGROUPS_PER_DIMENSION: u32 = 65535;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuError {
    /// No Vulkan, DX12 or Metal adapter: the host keeps drawing in software
    NoAdapter(String),
    Device(String),
    /// wgpu refused a command: a bug in this crate
    Validation(String),
    Readback(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter(reason) => write!(f, "no GPU adapter: {reason}"),
            Self::Device(reason) => write!(f, "GPU device: {reason}"),
            Self::Validation(reason) => write!(f, "GPU validation: {reason}"),
            Self::Readback(reason) => write!(f, "GPU readback: {reason}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// What the host can log about the device
#[derive(Debug, Clone)]
pub struct AdapterSummary {
    pub name: String,
    pub backend: String,
    pub driver: String,
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: AdapterSummary,
    clear: ClearPipeline,
    /// 64-bit integers in shaders, which the scene renderer's exact arithmetic needs (Metal on Apple3 and later,
    /// DX12 on SM 6.0, nearly every Vulkan driver)
    int64: bool,
}

struct ClearPipeline {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl Gpu {
    /// Opens the best adapter. Slow (tens of milliseconds): create once, when a host first asks to draw.
    pub fn new() -> Result<Self, GpuError> {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL;
        let instance = wgpu::Instance::new(descriptor);

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|error| GpuError::NoAdapter(error.to_string()))?;
        let info = adapter.get_info();
        let summary = AdapterSummary {
            name: info.name,
            backend: info.backend.to_string(),
            driver: [info.driver, info.driver_info]
                .into_iter()
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" "),
        };

        let int64 = adapter.features().contains(wgpu::Features::SHADER_INT64);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("CS3D Renderer"),
            required_features: if int64 {
                wgpu::Features::SHADER_INT64
            } else {
                wgpu::Features::empty()
            },
            ..Default::default()
        }))
        .map_err(|error| GpuError::Device(error.to_string()))?;

        // wgpu panics on errors nobody captured, and a panic aborts the host. Work is wrapped in error scopes, so
        // anything that lands here is reported and otherwise ignored.
        device.on_uncaptured_error(Arc::new(|error| {
            eprintln!("CS3D Renderer: uncaptured GPU error: {error}")
        }));

        let clear = ClearPipeline::new(&device);
        Ok(Self {
            device,
            queue,
            adapter: summary,
            clear,
            int64,
        })
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn adapter(&self) -> &AdapterSummary {
        &self.adapter
    }

    /// Fills a `width`×`height` frame of palette indices with `index` on the GPU and reads it back: the smallest
    /// round trip through a compute pipeline and readback.
    pub fn clear_frame(&self, width: u32, height: u32, index: u8) -> Result<Vec<u8>, GpuError> {
        let pixels = u64::from(width) * u64::from(height);
        let words = u32::try_from(pixels.div_ceil(4))
            .map_err(|_| GpuError::Validation(format!("frame {width}×{height} too large")))?;
        if words == 0 {
            return Ok(Vec::new());
        }
        let size = u64::from(words) * 4;

        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clear params"),
            size: 8,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let value = u32::from_ne_bytes([index; 4]);
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&words.to_ne_bytes());
        bytes[4..].copy_from_slice(&value.to_ne_bytes());
        self.queue.write_buffer(&params, 0, &bytes);

        let frame = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clear"),
            layout: &self.clear.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: frame.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("clear") });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clear"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let (x, y) = workgroups(words);
            pass.dispatch_workgroups(x, y, 1);
        }
        encoder.copy_buffer_to_buffer(&frame, 0, &readback, 0, size);
        self.queue.submit([encoder.finish()]);

        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(GpuError::Validation(error.to_string()));
        }
        self.read(&readback, pixels as usize)
    }

    // Maps a finished buffer and copies out its first `len` bytes
    fn read(&self, buffer: &wgpu::Buffer, len: usize) -> Result<Vec<u8>, GpuError> {
        let mut indices = Vec::new();
        self.read_with(buffer, len.div_ceil(4) as u64 * 4, |mapped| {
            indices = mapped[..len].to_vec()
        })?;
        Ok(indices)
    }

    // Waits for a buffer's work, maps its first `size` bytes (a multiple of 4) and hands them to `read`
    fn read_with(&self, buffer: &wgpu::Buffer, size: u64, read: impl FnOnce(&[u8])) -> Result<(), GpuError> {
        let (sender, receiver) = mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, ..size, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| GpuError::Readback(error.to_string()))?;
        receiver
            .recv()
            .map_err(|error| GpuError::Readback(error.to_string()))?
            .map_err(|error| GpuError::Readback(error.to_string()))?;
        {
            let view = buffer
                .get_mapped_range(..size)
                .map_err(|error| GpuError::Readback(error.to_string()))?;
            read(&view);
        }
        buffer.unmap();
        Ok(())
    }
}

impl ClearPipeline {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("clear.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clear"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clear"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("clear"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("clear"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline, layout }
    }
}

// Workgroups to cover `words`, wrapping into y past the per-dimension limit (the shader undoes it)
fn workgroups(words: u32) -> (u32, u32) {
    let groups = words.div_ceil(WORKGROUP_SIZE);
    if groups <= MAX_WORKGROUPS_PER_DIMENSION {
        (groups, 1)
    } else {
        (
            MAX_WORKGROUPS_PER_DIMENSION,
            groups.div_ceil(MAX_WORKGROUPS_PER_DIMENSION),
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    // A machine without a GPU (most CI) skips, unless CS3D_RENDERER_REQUIRE_GPU is set
    pub(crate) fn gpu() -> Option<Gpu> {
        match Gpu::new() {
            Ok(gpu) => Some(gpu),
            Err(error) if std::env::var_os("CS3D_RENDERER_REQUIRE_GPU").is_none() => {
                eprintln!("skipping: {error}");
                None
            }
            Err(error) => panic!("{error}"),
        }
    }

    #[test]
    fn workgroups_wrap_past_the_limit() {
        assert_eq!(workgroups(1), (1, 1));
        assert_eq!(workgroups(64 * 65535), (65535, 1));
        assert_eq!(workgroups(64 * 65535 + 1), (65535, 2));
    }

    #[test]
    fn clears_and_reads_back() {
        let Some(gpu) = gpu() else { return };
        eprintln!("{:?}", gpu.adapter());
        // Odd sizes: the last word is partial
        for (width, height, index) in [(1, 1, 7), (3, 5, 0xAB), (1920, 1080, 0xFF)] {
            let frame = gpu.clear_frame(width, height, index).unwrap();
            assert_eq!(frame.len(), (width * height) as usize);
            assert!(frame.iter().all(|&i| i == index), "{width}×{height}");
        }
        assert!(gpu.clear_frame(0, 10, 1).unwrap().is_empty());
    }

    #[test]
    fn clears_past_one_dispatch_row() {
        let Some(gpu) = gpu() else { return };
        // 7680×4320 needs more than 65535 workgroups
        let frame = gpu.clear_frame(7680, 4320, 0x42).unwrap();
        assert!(frame.iter().all(|&i| i == 0x42));
    }
}
