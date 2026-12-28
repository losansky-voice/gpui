//! Draws NV12 video frames that a decoder left in GPU memory, without copying them.
//!
//! Three parties share a frame's DMABuf, and Vulkan tracks none of the sharing by itself:
//!
//! - The decoder may still be writing when the frame is painted. The kernel keeps the fences of
//!   those writes with the buffer. [`Writers`] turns them into a semaphore that the frame's
//!   submission waits for on the GPU.
//! - The decoder's writes reach memory outside of this Vulkan device. Each submission acquires
//!   the buffer from the foreign queue family before it reads, and releases it afterwards.
//! - The decoder must not reuse the buffer while it is read. [`Submitted`] holds the caller's
//!   `keep_alive` until the GPU has finished the submission.

use crate::WgpuAtlas;
use crate::wgpu_atlas::ReclaimPollState;
use crate::wgpu_renderer::PodBounds;
use anyhow::{Context as _, Result};
use ash::{ext, khr, vk};
use bytemuck::{Pod, Zeroable};
use gpui::{PaintSurface, Scene, VideoAdapter, VideoColor, VideoSource, VideoSurface};
use parking_lot::Mutex;
use std::any::Any;
use std::ffi::CStr;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use wgpu::hal::api::Vulkan;

/// How long a buffer stays imported after it was last drawn. Every decoder cycles through a small
/// pool, and importing a buffer again for every frame would cost time. A pool that isn't used any
/// more is let go with the next frame after this.
const KEEP_IMPORT: Duration = Duration::from_secs(1);

/// The most buffers that stay imported. Only protects the memory from a caller that brings a new
/// buffer for every frame: H.264 pools have up to 16 pictures plus a few, and most far fewer.
const MAX_IMPORTS: usize = 64;

/// The most samples per axis that shrinking averages for one pixel.
const MAX_TAPS: u32 = 8;

/// How long to block for a decoder whose fences can't be waited for on the GPU.
const WRITE_TIMEOUT: Duration = Duration::from_millis(500);

/// Device extensions that wgpu doesn't enable but sharing frames with a decoder needs.
const SHARING_EXTENSIONS: [&CStr; 2] = [
    khr::external_semaphore_fd::NAME,
    ext::queue_family_foreign::NAME,
];

/// Matches `SurfaceParams` in `shaders.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SurfaceParams {
    bounds: PodBounds,
    content_mask: PodBounds,
    /// The rows map `(y, cb, cr, 1)` to red, green and blue.
    ycbcr_to_rgb: [[f32; 4]; 3],
    /// The picture's size in luma pixels.
    source_size: [f32; 2],
    luma_taps: [u32; 2],
    chroma_taps: [u32; 2],
    pad: [u32; 2],
}

impl SurfaceParams {
    fn new(surface: &PaintSurface) -> Self {
        let bounds = PodBounds::from(surface.bounds);
        let source_size = [surface.video.width as f32, surface.video.height as f32];
        let [luma_taps, chroma_taps] = [1., 2.].map(|subsampling| {
            [0, 1].map(|axis| taps(source_size[axis] / subsampling / bounds.size[axis]))
        });
        Self {
            bounds,
            content_mask: surface.content_mask.bounds.into(),
            ycbcr_to_rgb: ycbcr_to_rgb(surface.video.color),
            source_size,
            luma_taps,
            chroma_taps,
            pad: [0; 2],
        }
    }
}

/// How many samples cover `texels` texels along one axis. The slack keeps rounding from
/// softening a frame that is drawn at its own size.
fn taps(texels: f32) -> u32 {
    ((texels - 0.01).ceil() as u32).clamp(1, MAX_TAPS)
}

fn ycbcr_to_rgb(color: VideoColor) -> [[f32; 4]; 3] {
    // The luma weights of red and blue in BT.709.
    let (red, blue) = (0.2126, 0.0722);
    let green = 1. - red - blue;
    let (luma_scale, luma_zero, chroma_scale) = match color {
        VideoColor::Bt709Limited => (255. / 219., 16. / 255., 255. / 224.),
        VideoColor::Bt709Full => (1., 0., 1.),
    };
    let chroma_zero = 128. / 255.;
    let row = |cb: f32, cr: f32| {
        let (cb, cr) = (cb * chroma_scale, cr * chroma_scale);
        let constant = -luma_scale * luma_zero - (cb + cr) * chroma_zero;
        [luma_scale, cb, cr, constant]
    };
    let (cb_to_blue, cr_to_red) = (2. * (1. - blue), 2. * (1. - red));
    [
        row(0., cr_to_red),
        row(-cb_to_blue * blue / green, -cr_to_red * red / green),
        row(cb_to_blue, 0.),
    ]
}

/// Requests a device like [`wgpu::Adapter::request_device`], and on Vulkan enables those of
/// [`SHARING_EXTENSIONS`] that the driver has.
pub(crate) async fn request_device(
    adapter: &wgpu::Adapter,
    descriptor: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue)> {
    let mut descriptor = descriptor.clone();
    // `request_device` adds this feature by itself, `create_device_from_hal` doesn't.
    descriptor.required_features |= adapter.features() & wgpu::Features::CORE_FEATURES_AND_LIMITS;

    // SAFETY: The adapter is only used to open a device while the guard keeps it alive.
    let opened = unsafe { adapter.as_hal::<Vulkan>() }.and_then(|hal| {
        let extensions = SHARING_EXTENSIONS
            .into_iter()
            .filter(|name| hal.physical_device_capabilities().supports_extension(name))
            .collect::<Vec<_>>();
        if extensions.is_empty() {
            return None;
        }
        // SAFETY: Callers request a subset of the adapter's features and limits, and the
        // callback only adds extensions the driver supports.
        let opened = unsafe {
            hal.open_with_callback(
                descriptor.required_features,
                &descriptor.required_limits,
                &descriptor.memory_hints,
                Some(Box::new(move |arguments| {
                    arguments.extensions.extend(extensions)
                })),
            )
        };
        opened
            .inspect_err(|error| log::warn!("Opening a device for video failed: {error}"))
            .ok()
    });
    Ok(match opened {
        // SAFETY: The device was opened from this adapter with this descriptor.
        Some(opened) => unsafe { adapter.create_device_from_hal(opened, &descriptor) }?,
        None => adapter.request_device(&descriptor).await?,
    })
}

/// The DRM render node of the GPU behind `adapter`, if a Vulkan driver reports one.
fn render_node(adapter: &wgpu::Adapter) -> Option<PathBuf> {
    // SAFETY: The handles are only used to query properties while the guard keeps them alive.
    let adapter = unsafe { adapter.as_hal::<Vulkan>() }?;
    if !adapter
        .physical_device_capabilities()
        .supports_extension(ext::physical_device_drm::NAME)
    {
        return None;
    }
    let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
    // SAFETY: The physical device belongs to this instance, and the driver supports the extension
    // whose struct is chained.
    unsafe {
        adapter
            .shared_instance()
            .raw_instance()
            .get_physical_device_properties2(adapter.raw_physical_device(), &mut properties);
    }
    (drm.has_render == vk::TRUE)
        .then(|| PathBuf::from(format!("/dev/dri/renderD{}", drm.render_minor)))
}

/// The memory layout an import was made for. A frame that differs needs a new import, even if
/// its buffer has the same key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    width: u32,
    height: u32,
    modifier: u64,
    planes: [(u64, u64); 2],
}

/// Tells DMABufs apart. The kernel numbers them, and all file descriptors of one share its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BufferId {
    device: libc::dev_t,
    inode: libc::ino_t,
}

impl BufferId {
    fn of(fd: &OwnedFd) -> Result<Self> {
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `stat` has room for the result, which is only read if the call succeeded.
        let stat = unsafe {
            if libc::fstat(fd.as_raw_fd(), stat.as_mut_ptr()) != 0 {
                return Err(std::io::Error::last_os_error()).context("identifying its buffer");
            }
            stat.assume_init()
        };
        Ok(Self {
            device: stat.st_dev,
            inode: stat.st_ino,
        })
    }
}

/// One buffer as a luma and a chroma texture over the same memory.
#[derive(Clone)]
struct Import {
    key: u64,
    buffer: BufferId,
    layout: Layout,
    planes: [wgpu::Texture; 2],
    last_drawn: Instant,
}

/// The video surfaces of one frame, ready to be drawn.
#[derive(Default)]
pub(crate) struct VideoFrame {
    /// One entry per surface of the scene. `None` when the surface can't be drawn.
    pub(crate) bind_groups: Vec<Option<wgpu::BindGroup>>,
    /// The buffers the frame reads, each once.
    imports: Vec<Import>,
    buffers: Vec<Arc<OwnedFd>>,
    keep_alive: Vec<Arc<dyn Any + Send + Sync>>,
}

pub(crate) struct DmabufRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    gpu_name: String,
    render_node: Option<PathBuf>,
    /// Least recently drawn first.
    imports: Vec<Import>,
    #[cfg(any(test, feature = "headless-renderer"))]
    imports_made: usize,
    /// Separate from the atlas's, which stops when the window closes. The decoder still needs the
    /// window's last frames back then.
    reclaim_poll: Arc<Mutex<ReclaimPollState>>,
    error: Option<String>,
}

impl DmabufRenderer {
    pub(crate) fn new(
        adapter: &wgpu::Adapter,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
    ) -> Self {
        Self {
            device,
            queue,
            gpu_name: adapter.get_info().name,
            render_node: render_node(adapter),
            imports: Vec::new(),
            #[cfg(any(test, feature = "headless-renderer"))]
            imports_made: 0,
            reclaim_poll: Arc::default(),
            error: None,
        }
    }

    pub(crate) fn adapter(&self) -> VideoAdapter {
        VideoAdapter {
            render_node: self.render_node.clone(),
        }
    }

    pub(crate) fn take_error(&mut self) -> Option<String> {
        self.error.take()
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn cached_imports(&self) -> usize {
        self.imports.len()
    }

    #[cfg(any(test, feature = "headless-renderer"))]
    pub(crate) fn imports_made(&self) -> usize {
        self.imports_made
    }

    /// Imports the scene's video buffers and binds them for drawing.
    pub(crate) fn prepare(
        &mut self,
        scene: &Scene,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> VideoFrame {
        let mut frame = VideoFrame::default();
        if scene.surfaces.is_empty() {
            // The videos have ended. wgpu frees the memory once the GPU is done with it.
            self.imports.clear();
            return frame;
        }
        let now = Instant::now();
        for surface in &scene.surfaces {
            let VideoSource::Dmabuf { fd, .. } = &surface.video.source;
            let import = match self.import(&surface.video, now) {
                Ok(import) => import,
                Err(error) => {
                    self.error = Some(format!("Can't show a video frame: {error:#}"));
                    frame.bind_groups.push(None);
                    continue;
                }
            };
            let bind_group = self.bind(surface, &import, layout, sampler);
            frame.bind_groups.push(Some(bind_group));
            frame.keep_alive.push(surface.keep_alive.clone());
            if !frame
                .imports
                .iter()
                .any(|other| other.planes == import.planes)
            {
                frame.imports.push(import);
                frame.buffers.push(fd.clone());
            }
        }
        // After the loop, so that a buffer which is drawn again after a pause stays.
        self.imports
            .retain(|import| now.duration_since(import.last_drawn) < KEEP_IMPORT);
        frame
    }

    fn bind(
        &self,
        surface: &PaintSurface,
        import: &Import,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("video_surface_params"),
            size: std::mem::size_of::<SurfaceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params, 0, bytemuck::bytes_of(&SurfaceParams::new(surface)));
        let [luma, chroma] = import
            .planes
            .each_ref()
            .map(|plane| plane.create_view(&wgpu::TextureViewDescriptor::default()));
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("video_surface"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&luma),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&chroma),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        })
    }

    /// Returns the cached import of the surface's buffer, or imports it.
    fn import(&mut self, surface: &VideoSurface, now: Instant) -> Result<Import> {
        let VideoSource::Dmabuf {
            key,
            fd,
            modifier,
            planes,
        } = &surface.source;
        let layout = Layout {
            width: surface.width,
            height: surface.height,
            modifier: *modifier,
            planes: *planes,
        };
        let buffer = BufferId::of(fd)?;
        let cached = self.imports.iter().position(|import| import.key == *key);
        let cached = cached.map(|index| self.imports.remove(index));
        let import =
            match cached.filter(|import| import.buffer == buffer && import.layout == layout) {
                Some(import) => Import {
                    last_drawn: now,
                    ..import
                },
                None => {
                    let planes = self.import_planes(fd, layout)?;
                    #[cfg(any(test, feature = "headless-renderer"))]
                    {
                        self.imports_made += 1;
                    }
                    Import {
                        key: *key,
                        buffer,
                        layout,
                        planes,
                        last_drawn: now,
                    }
                }
            };
        // The frame that drew the evicted buffer may still be running. wgpu keeps textures until
        // the submissions that use them have finished.
        if self.imports.len() == MAX_IMPORTS {
            self.imports.remove(0);
        }
        self.imports.push(import.clone());
        Ok(import)
    }

    fn import_planes(&self, fd: &Arc<OwnedFd>, layout: Layout) -> Result<[wgpu::Texture; 2]> {
        let limit = self.device.limits().max_texture_dimension_2d;
        anyhow::ensure!(
            (1..=limit).contains(&layout.width) && (1..=limit).contains(&layout.height),
            "its size of {}x{} pixels is outside of 1 to {limit}",
            layout.width,
            layout.height,
        );
        let luma = Plane {
            format: wgpu::TextureFormat::R8Unorm,
            vk_format: vk::Format::R8_UNORM,
            width: layout.width,
            height: layout.height,
            row_bytes: u64::from(layout.width),
            offset: layout.planes[0].0,
            stride: layout.planes[0].1,
        };
        let chroma = Plane {
            format: wgpu::TextureFormat::Rg8Unorm,
            vk_format: vk::Format::R8G8_UNORM,
            width: layout.width.div_ceil(2),
            height: layout.height.div_ceil(2),
            row_bytes: u64::from(layout.width.div_ceil(2)) * 2,
            offset: layout.planes[1].0,
            stride: layout.planes[1].1,
        };
        let buffer_size = buffer_size(fd)?;
        for plane in [&luma, &chroma] {
            plane.check(buffer_size)?;
            self.check_modifier(plane, layout)?;
        }
        Ok([
            self.import_plane(fd, &luma, layout.modifier)?,
            self.import_plane(fd, &chroma, layout.modifier)?,
        ])
    }

    /// Asks the driver whether it can sample the frame. Creating an image with a modifier the
    /// driver doesn't know is undefined behavior, not an error.
    fn check_modifier(&self, plane: &Plane, layout: Layout) -> Result<()> {
        // SAFETY: The handles are only used while the guard keeps the device alive.
        let device = unsafe { self.device.as_hal::<Vulkan>() }.with_context(|| {
            format!(
                "video needs Vulkan, but the window draws with another graphics API on {}. Check \
                 that a Vulkan driver is installed",
                self.gpu_name
            )
        })?;
        for extension in [
            ext::external_memory_dma_buf::NAME,
            ext::image_drm_format_modifier::NAME,
        ] {
            anyhow::ensure!(
                device.enabled_device_extensions().contains(&extension),
                "the Vulkan driver of {} lacks {}. Updating the graphics driver may help",
                self.gpu_name,
                extension.to_string_lossy(),
            );
        }
        let mut modifier_info = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(layout.modifier)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut external_info = vk::PhysicalDeviceExternalImageFormatInfo::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(plane.vk_format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .push_next(&mut modifier_info)
            .push_next(&mut external_info);
        let mut external = vk::ExternalImageFormatProperties::default();
        let mut properties = vk::ImageFormatProperties2::default().push_next(&mut external);
        // SAFETY: The physical device belongs to this instance, and the extensions whose structs
        // are chained were checked above.
        let supported = unsafe {
            device
                .shared_instance()
                .raw_instance()
                .get_physical_device_image_format_properties2(
                    device.raw_physical_device(),
                    &info,
                    &mut properties,
                )
        };
        let max_extent = properties.image_format_properties.max_extent;
        let importable = external
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE);
        match supported {
            Ok(())
                if importable
                    && plane.width <= max_extent.width
                    && plane.height <= max_extent.height =>
            {
                Ok(())
            }
            Ok(()) | Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => {
                Err(self.foreign_frame(layout, "can't read its memory layout"))
            }
            Err(error) => Err(error).context("asking the driver for its video formats"),
        }
    }

    fn import_plane(
        &self,
        fd: &Arc<OwnedFd>,
        plane: &Plane,
        modifier: u64,
    ) -> Result<wgpu::Texture> {
        let size = wgpu::Extent3d {
            width: plane.width,
            height: plane.height,
            depth_or_array_layers: 1,
        };
        let hal_texture = {
            // SAFETY: The device is only used while the guard keeps it alive.
            let device = unsafe { self.device.as_hal::<Vulkan>() }.context("no Vulkan device")?;
            let fd = fd
                .as_fd()
                .try_clone_to_owned()
                .context("duplicating the buffer's file descriptor")?;
            // SAFETY: `check_modifier` made sure the driver accepts this format, modifier and
            // size, and `Plane::check` that the plane lies within the buffer.
            unsafe {
                device.texture_from_dmabuf_fd(
                    fd,
                    &wgpu::hal::TextureDescriptor {
                        label: Some("video_plane"),
                        size,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: plane.format,
                        usage: wgpu::TextureUses::RESOURCE,
                        memory_flags: wgpu::hal::MemoryFlags::empty(),
                        view_formats: Vec::new(),
                        texture_binding_view_dimension: None,
                    },
                    modifier,
                    plane.stride,
                    plane.offset,
                )
            }
        }
        .map_err(|error| {
            anyhow::anyhow!(
                "{} can't open its memory ({error}). {}",
                self.describe_gpu(),
                self.advice()
            )
        })?;
        // SAFETY: The texture was created from this device with this description. Every submission
        // moves it to the `RESOURCE` state before it is read, see `transfer`.
        Ok(unsafe {
            self.device.create_texture_from_hal::<Vulkan>(
                hal_texture,
                &wgpu::TextureDescriptor {
                    label: Some("video_plane"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: plane.format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                },
                wgpu::TextureUses::RESOURCE,
                true,
            )
        })
    }

    fn foreign_frame(&self, layout: Layout, problem: &str) -> anyhow::Error {
        anyhow::anyhow!(
            "{} {problem} ({}x{} NV12, DRM format modifier {:#x}). {}",
            self.describe_gpu(),
            layout.width,
            layout.height,
            layout.modifier,
            self.advice(),
        )
    }

    fn describe_gpu(&self) -> String {
        match &self.render_node {
            Some(node) => format!("{} ({})", self.gpu_name, node.display()),
            None => self.gpu_name.clone(),
        }
    }

    fn advice(&self) -> String {
        let window_gpu = match &self.render_node {
            Some(node) => format!("the window's GPU, {}", node.display()),
            None => "the window's GPU".to_owned(),
        };
        format!("It was probably decoded on another GPU. Decode it on {window_gpu}")
    }

    /// Submits `commands`, which draw `frame`, once the decoder has finished writing, and keeps
    /// the frame's buffers until the GPU has finished reading.
    pub(crate) fn submit(&mut self, commands: wgpu::CommandBuffer, frame: VideoFrame) {
        if frame.imports.is_empty() {
            self.queue.submit(std::iter::once(commands));
            return;
        }
        let acquire = self.transfer(&frame.imports, Transfer::Acquire);
        let release = self.transfer(&frame.imports, Transfer::Release);
        let writers = Writers::stage(&self.device, &self.queue, &frame.buffers);
        self.queue.submit([acquire, commands, release]);
        let semaphores = match writers {
            Ok(writers) => writers.submitted(&self.queue),
            Err(error) => {
                self.error = Some(format!("A video frame may be incomplete: {error:#}"));
                Vec::new()
            }
        };

        let submitted = Submitted {
            _keep_alive: frame.keep_alive,
            _imports: frame.imports,
            semaphores,
            device: (*self.device).clone(),
        };
        self.queue.on_submitted_work_done(move || drop(submitted));
        // wgpu notices finished work only when it submits or polls. Without this, the last frame
        // before the window goes idle would never be given back to its decoder.
        WgpuAtlas::schedule_reclaim_poll_with(
            self.device.clone(),
            self.queue.clone(),
            self.reclaim_poll.clone(),
        );
    }

    /// Records the transfer of the imports between the decoder and this device's queue.
    ///
    /// wgpu doesn't know that anyone else uses the textures, so it records no barriers for this.
    fn transfer(&self, imports: &[Import], transfer: Transfer) -> wgpu::CommandBuffer {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("video_transfer"),
            });
        // SAFETY: The device is only used while the guard keeps it alive.
        if let Some(device) = unsafe { self.device.as_hal::<Vulkan>() } {
            let foreign = if device
                .enabled_device_extensions()
                .contains(&ext::queue_family_foreign::NAME)
            {
                vk::QUEUE_FAMILY_FOREIGN_EXT
            } else {
                vk::QUEUE_FAMILY_EXTERNAL
            };
            let own = device.queue_family_index();
            let barriers = imports
                .iter()
                .flat_map(|import| &import.planes)
                .filter_map(|plane| {
                    // SAFETY: The handle is used while `imports` keeps the texture alive, and
                    // `Submitted` keeps it until the GPU has finished.
                    let image = unsafe { plane.as_hal::<Vulkan>()?.raw_handle() };
                    let barrier = vk::ImageMemoryBarrier::default()
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        });
                    // Outside of this device, the image is in the general layout. That keeps the
                    // contents, unlike acquiring it from the undefined layout.
                    Some(match transfer {
                        Transfer::Acquire => barrier
                            .old_layout(vk::ImageLayout::GENERAL)
                            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .dst_access_mask(vk::AccessFlags::SHADER_READ)
                            .src_queue_family_index(foreign)
                            .dst_queue_family_index(own),
                        Transfer::Release => barrier
                            .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .src_queue_family_index(own)
                            .dst_queue_family_index(foreign),
                    })
                })
                .collect::<Vec<_>>();
            // The acquire starts at the stage that `Writers` makes wait.
            let (from, to) = match transfer {
                Transfer::Acquire => (READ_STAGE, READ_STAGE),
                Transfer::Release => (READ_STAGE, vk::PipelineStageFlags::BOTTOM_OF_PIPE),
            };
            // SAFETY: The encoder is new, so it is outside of any pass, and the images belong to
            // the same device.
            unsafe {
                encoder.as_hal_mut::<Vulkan, _, _>(|encoder| {
                    if let Some(encoder) = encoder {
                        device.raw_device().cmd_pipeline_barrier(
                            encoder.raw_handle(),
                            from,
                            to,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &barriers,
                        );
                    }
                });
            }
        }
        encoder.finish()
    }
}

/// The pipeline stage that reads video.
const READ_STAGE: vk::PipelineStageFlags = vk::PipelineStageFlags::FRAGMENT_SHADER;

#[derive(Clone, Copy)]
enum Transfer {
    /// From the decoder to this device.
    Acquire,
    /// Back to the decoder.
    Release,
}

struct Plane {
    format: wgpu::TextureFormat,
    vk_format: vk::Format,
    width: u32,
    height: u32,
    row_bytes: u64,
    offset: u64,
    stride: u64,
}

impl Plane {
    /// Fails if the plane reaches beyond a buffer of `size` bytes, which would make the GPU read
    /// memory that isn't the frame's.
    fn check(&self, size: u64) -> Result<()> {
        let end = self
            .stride
            .checked_mul(u64::from(self.height) - 1)
            .and_then(|start_of_last_row| start_of_last_row.checked_add(self.row_bytes))
            .and_then(|length| length.checked_add(self.offset));
        anyhow::ensure!(
            self.stride >= self.row_bytes && end.is_some_and(|end| end <= size),
            "a {}x{} plane at offset {} with a stride of {} doesn't fit its buffer of {size} bytes",
            self.width,
            self.height,
            self.offset,
            self.stride,
        );
        Ok(())
    }
}

fn buffer_size(fd: &OwnedFd) -> Result<u64> {
    // SAFETY: Seeking a DMABuf only reports its size.
    let size = unsafe { libc::lseek(fd.as_raw_fd(), 0, libc::SEEK_END) };
    u64::try_from(size)
        .map_err(|_| std::io::Error::last_os_error())
        .context("its file descriptor isn't a DMABuf")
}

/// Semaphores that the next submission waits for: the decoder's unfinished writes.
struct Writers {
    semaphores: Vec<vk::Semaphore>,
}

impl Writers {
    /// Makes the next submission to `queue` wait for the pending writes to `buffers`. Blocks for
    /// them instead when the kernel or the driver can't hand their fences to the GPU.
    fn stage(device: &wgpu::Device, queue: &wgpu::Queue, buffers: &[Arc<OwnedFd>]) -> Result<Self> {
        // SAFETY: Both are only used while the guards keep them alive.
        let (device, queue) = unsafe { (device.as_hal::<Vulkan>(), queue.as_hal::<Vulkan>()) };
        let (device, queue) = device.zip(queue).context("no Vulkan device")?;
        let importer = device
            .enabled_device_extensions()
            .contains(&khr::external_semaphore_fd::NAME)
            .then(|| {
                khr::external_semaphore_fd::Device::new(
                    device.shared_instance().raw_instance(),
                    device.raw_device(),
                )
            });
        let mut semaphores = Vec::new();
        let mut unfinished = Ok(());
        for buffer in buffers {
            // Usually the decoder is done by the time its frame is drawn.
            if wait_for_writes(buffer, Duration::ZERO).is_ok() {
                continue;
            }
            let semaphore = importer
                .as_ref()
                .context("the driver can't import fences")
                .and_then(|importer| {
                    let fence = export_write_fence(buffer)?;
                    import_fence(device.raw_device(), importer, fence)
                });
            match semaphore {
                Ok(semaphore) => {
                    queue.add_wait_semaphore(semaphore, None, READ_STAGE);
                    semaphores.push(semaphore);
                }
                Err(error) => {
                    log::debug!("Blocking until a video frame is decoded: {error:#}");
                    unfinished = unfinished.and(wait_for_writes(buffer, WRITE_TIMEOUT));
                }
            }
        }
        if let Err(error) = unfinished {
            // The caller submits anyway, so the semaphores have to be out of the way.
            for semaphore in semaphores {
                queue.remove_wait_semaphore(semaphore);
                // SAFETY: No submission uses the semaphore.
                unsafe { device.raw_device().destroy_semaphore(semaphore, None) };
            }
            return Err(error);
        }
        Ok(Self { semaphores })
    }

    /// Returns the semaphores the submission waits for, which must live until it has finished.
    fn submitted(self, queue: &wgpu::Queue) -> Vec<vk::Semaphore> {
        // A submission that failed validation left its semaphores staged. A later one must not
        // wait for them, because they are destroyed with this frame.
        // SAFETY: The queue is only used while the guard keeps it alive.
        if let Some(queue) = unsafe { queue.as_hal::<Vulkan>() } {
            for semaphore in &self.semaphores {
                queue.remove_wait_semaphore(*semaphore);
            }
        }
        self.semaphores
    }
}

/// Waits until nothing writes to the DMABuf any more.
fn wait_for_writes(buffer: &OwnedFd, timeout: Duration) -> Result<()> {
    let mut poll = libc::pollfd {
        fd: buffer.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: `poll` points to one valid entry for the duration of the call.
    let ready = unsafe { libc::poll(&mut poll, 1, timeout.as_millis() as libc::c_int) };
    anyhow::ensure!(
        ready == 1 && poll.revents & libc::POLLIN != 0,
        "the decoder didn't finish it within {timeout:?}"
    );
    Ok(())
}

/// Returns a sync file that signals once the writes submitted so far have finished.
fn export_write_fence(buffer: &OwnedFd) -> Result<OwnedFd> {
    /// `struct dma_buf_export_sync_file` from `linux/dma-buf.h`.
    #[repr(C)]
    struct ExportSyncFile {
        flags: u32,
        fd: i32,
    }
    /// `DMA_BUF_IOCTL_EXPORT_SYNC_FILE`
    const EXPORT_SYNC_FILE: libc::Ioctl = libc::_IOWR::<ExportSyncFile>(b'b' as u32, 2);
    /// `DMA_BUF_SYNC_READ`: the fences a reader has to wait for.
    const SYNC_READ: u32 = 1;

    let mut export = ExportSyncFile {
        flags: SYNC_READ,
        fd: -1,
    };
    // SAFETY: The struct has the layout the kernel expects and outlives the call.
    let result = unsafe { libc::ioctl(buffer.as_raw_fd(), EXPORT_SYNC_FILE, &mut export) };
    if result != 0 {
        return Err(std::io::Error::last_os_error()).context("exporting the buffer's fences");
    }
    // SAFETY: The kernel returned a new file descriptor that nothing else owns.
    Ok(unsafe { OwnedFd::from_raw_fd(export.fd) })
}

fn import_fence(
    device: &ash::Device,
    importer: &khr::external_semaphore_fd::Device,
    fence: OwnedFd,
) -> Result<vk::Semaphore> {
    // SAFETY: The device is alive, and the create info has no pointers.
    let semaphore = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }
        .context("creating a semaphore")?;
    let raw_fence = fence.into_raw_fd();
    let info = vk::ImportSemaphoreFdInfoKHR::default()
        .semaphore(semaphore)
        .flags(vk::SemaphoreImportFlags::TEMPORARY)
        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
        .fd(raw_fence);
    // SAFETY: The semaphore is new and the descriptor is a sync file. The driver owns it on
    // success.
    if let Err(error) = unsafe { importer.import_semaphore_fd(&info) } {
        // SAFETY: The failed import left both with this function.
        unsafe {
            device.destroy_semaphore(semaphore, None);
            drop(OwnedFd::from_raw_fd(raw_fence));
        }
        return Err(error).context("importing the buffer's fences");
    }
    Ok(semaphore)
}

/// What a submitted frame needs until the GPU has finished it.
struct Submitted {
    _keep_alive: Vec<Arc<dyn Any + Send + Sync>>,
    /// The transfer commands use the textures without wgpu knowing.
    _imports: Vec<Import>,
    semaphores: Vec<vk::Semaphore>,
    device: wgpu::Device,
}

impl Drop for Submitted {
    fn drop(&mut self) {
        // SAFETY: The device is only used while the guard keeps it alive.
        if let Some(device) = unsafe { self.device.as_hal::<Vulkan>() } {
            for semaphore in self.semaphores.drain(..) {
                // SAFETY: The submission that waited for the semaphore has finished.
                unsafe { device.raw_device().destroy_semaphore(semaphore, None) };
            }
        }
    }
}
