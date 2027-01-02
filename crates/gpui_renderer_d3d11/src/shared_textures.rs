//! Opens NV12 video frames that a decoder left in shared textures, without copying them.
//!
//! The decoder draws with a device of its own. Two things keep both from using a texture at once:
//!
//! - The texture's keyed mutex. [`VideoFrame`] holds it while the window's commands are recorded,
//!   which makes the GPU run them after the decoder's writes and before its next ones.
//! - The caller's `keep_alive`, which tells the decoder that it may pick the texture again.
//!   [`Releaser`] drops it once the GPU has finished the frame.

use std::{
    any::Any,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use gpui::{PaintSurface, Scene, VideoAdapter, VideoSampling, VideoSource, VideoSurface};
use windows::{
    Win32::{
        Foundation::{CompareObjectHandles, HANDLE, S_OK, WAIT_TIMEOUT},
        Graphics::{
            Direct3D::D3D11_SRV_DIMENSION_TEXTURE2D,
            Direct3D11::{
                D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_SHADER_RESOURCE_VIEW_DESC_0,
                D3D11_TEX2D_SRV, D3D11_TEXTURE2D_DESC, ID3D11Device, ID3D11Device1,
                ID3D11ShaderResourceView, ID3D11Texture2D,
            },
            Dxgi::{
                Common::{
                    DXGI_FORMAT, DXGI_FORMAT_NV12, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM,
                },
                IDXGIAdapter1, IDXGIDevice2, IDXGIKeyedMutex,
            },
        },
        System::Threading::{CreateEventW, WaitForSingleObject},
    },
    core::Interface,
};

/// How long a texture stays open after it was last drawn. Every decoder cycles through a small
/// pool, and opening a texture again for every frame would cost time. A pool that isn't used any
/// more is let go with the next frame after this.
const KEEP_IMPORT: Duration = Duration::from_secs(1);

/// The most textures that stay open. Only protects the memory from a caller that brings a new
/// texture for every frame: H.264 pools have up to 16 pictures plus a few, and most far fewer.
const MAX_IMPORTS: usize = 64;

/// How long to block for a decoder that holds a texture's mutex. It only holds it while it
/// records its commands, not until the GPU has run them.
const WRITE_TIMEOUT: Duration = Duration::from_millis(500);

/// The key that decoders and windows lock and unlock the mutex with, see
/// [`VideoSource::SharedNv12`].
const MUTEX_KEY: u64 = 0;

/// Matches `Surface` in `shaders.hlsl`.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct SurfaceParams {
    bounds: [f32; 4],
    content_mask: [f32; 4],
    ycbcr_to_rgb: [[f32; 4]; 3],
    source_size: [f32; 2],
    /// The size of the texture, whose top left corner is the picture.
    texture_size: [f32; 2],
    luma_taps: [u32; 2],
    chroma_taps: [u32; 2],
    /// Top left, top right, bottom right, bottom left.
    corner_radii: [f32; 4],
    visible_bounds: [f32; 4],
    opacity: f32,
}

impl SurfaceParams {
    fn new(surface: &PaintSurface, texture_size: [u32; 2]) -> Self {
        let rectangle = |bounds: gpui::Bounds<gpui::ScaledPixels>| {
            [
                bounds.origin.x.as_f32(),
                bounds.origin.y.as_f32(),
                bounds.size.width.as_f32(),
                bounds.size.height.as_f32(),
            ]
        };
        let bounds = rectangle(surface.bounds);
        let VideoSampling {
            ycbcr_to_rgb,
            source_size,
            luma_taps,
            chroma_taps,
        } = VideoSampling::new(&surface.video, [bounds[2], bounds[3]]);
        Self {
            bounds,
            content_mask: rectangle(surface.content_mask.bounds),
            ycbcr_to_rgb,
            source_size,
            texture_size: texture_size.map(|side| side as f32),
            luma_taps,
            chroma_taps,
            corner_radii: [
                surface.corner_radii.top_left,
                surface.corner_radii.top_right,
                surface.corner_radii.bottom_right,
                surface.corner_radii.bottom_left,
            ]
            .map(|radius| radius.as_f32()),
            visible_bounds: rectangle(surface.visible_bounds),
            opacity: surface.opacity,
        }
    }
}

/// One opened texture.
#[derive(Clone)]
struct Import {
    key: u64,
    /// Keeps the texture's identity comparable for as long as it is open.
    handle: Arc<OwnedHandle>,
    size: [u32; 2],
    mutex: IDXGIKeyedMutex,
    planes: Planes,
    last_drawn: Instant,
}

/// Views of a texture's luma and chroma.
#[derive(Clone)]
pub(crate) struct Planes {
    pub(crate) luma: Option<ID3D11ShaderResourceView>,
    pub(crate) chroma: Option<ID3D11ShaderResourceView>,
}

/// The right to use a texture. Dropping it gives the texture back to its decoder.
struct Lock(IDXGIKeyedMutex);

impl Lock {
    fn acquire(mutex: &IDXGIKeyedMutex) -> Result<Self> {
        // SAFETY: The arguments are plain values. The wrapper in `windows` maps timeouts and
        // abandoned mutexes to `Ok`, so this calls through the vtable to see them.
        let result = unsafe {
            (Interface::vtable(mutex).AcquireSync)(
                Interface::as_raw(mutex),
                MUTEX_KEY,
                WRITE_TIMEOUT.as_millis() as u32,
            )
        };
        anyhow::ensure!(
            result.0 as u32 != WAIT_TIMEOUT.0,
            "the decoder didn't finish it within {WRITE_TIMEOUT:?}"
        );
        result.ok().context("locking its texture")?;
        // `WAIT_ABANDONED`: the decoder's device is gone and never finished the frame.
        anyhow::ensure!(result == S_OK, "the decoder ended before it finished it");
        Ok(Self(mutex.clone()))
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        // SAFETY: `acquire` locked the mutex.
        if let Err(error) = unsafe { self.0.ReleaseSync(MUTEX_KEY) } {
            // Only happens when the device was lost, and then the texture is lost as well.
            log::warn!("Giving a video frame back failed: {error}");
        }
    }
}

/// The video surfaces of one frame, ready to be drawn.
#[derive(Default)]
pub(crate) struct VideoFrame {
    /// One entry per surface of the scene. `None` when the surface can't be drawn.
    pub(crate) planes: Vec<Option<Planes>>,
    /// One entry per surface of the scene, so that both have the same index.
    pub(crate) params: Vec<SurfaceParams>,
    /// The textures the frame reads, each once.
    locks: Vec<Lock>,
    keep_alive: Vec<Arc<dyn Any + Send + Sync>>,
}

pub(crate) struct SharedTextures {
    device: ID3D11Device,
    adapter: IDXGIAdapter1,
    /// Least recently drawn first.
    imports: Vec<Import>,
    #[cfg(any(test, feature = "headless-renderer"))]
    imports_made: usize,
    releaser: Releaser,
    error: Option<String>,
}

impl SharedTextures {
    pub(crate) fn new(device: &ID3D11Device, adapter: &IDXGIAdapter1) -> Self {
        Self {
            device: device.clone(),
            adapter: adapter.clone(),
            imports: Vec::new(),
            #[cfg(any(test, feature = "headless-renderer"))]
            imports_made: 0,
            releaser: Releaser::default(),
            error: None,
        }
    }

    pub(crate) fn adapter(&self) -> VideoAdapter {
        // SAFETY: The call has no preconditions.
        let description = unsafe { self.adapter.GetDesc1() }.ok();
        VideoAdapter {
            luid: description.map(|description| {
                let luid = description.AdapterLuid;
                i64::from(luid.HighPart) << 32 | i64::from(luid.LowPart)
            }),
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

    /// Opens and locks the scene's video textures. Pass the result to [`Self::finish`] when the
    /// scene is drawn.
    pub(crate) fn prepare(&mut self, scene: &Scene) -> VideoFrame {
        let mut frame = VideoFrame::default();
        if scene.surfaces.is_empty() {
            // The videos have ended. Direct3D frees the memory once the GPU is done with it.
            self.imports.clear();
            return frame;
        }
        let now = Instant::now();
        for surface in &scene.surfaces {
            let opened = self
                .import(&surface.video, now)
                .and_then(|import| frame.lock(&import).map(|()| import));
            match opened {
                Ok(import) => {
                    frame.params.push(SurfaceParams::new(surface, import.size));
                    frame.planes.push(Some(import.planes));
                    frame.keep_alive.push(surface.keep_alive.clone());
                }
                Err(error) => {
                    self.error = Some(format!("Can't show a video frame: {error:#}"));
                    frame.params.push(SurfaceParams::new(surface, [1; 2]));
                    frame.planes.push(None);
                }
            }
        }
        // After the loop, so that a texture which is drawn again after a pause stays.
        self.imports
            .retain(|import| now.duration_since(import.last_drawn) < KEEP_IMPORT);
        frame
    }

    /// Gives the textures back to their decoders, after all commands that read them have been
    /// recorded.
    pub(crate) fn finish(&mut self, frame: VideoFrame) {
        if frame.keep_alive.is_empty() {
            return;
        }
        drop(frame.locks);
        self.releaser
            .release_after_gpu(&self.device, frame.keep_alive);
    }

    /// Returns the open texture of the surface's handle, or opens it.
    fn import(&mut self, surface: &VideoSurface, now: Instant) -> Result<Import> {
        let VideoSource::SharedNv12 { key, handle } = &surface.source;
        let cached = self.imports.iter().position(|import| import.key == *key);
        let cached = cached.map(|index| self.imports.remove(index));
        let import = match cached.filter(|import| same_object(&import.handle, handle)) {
            Some(import) => Import {
                last_drawn: now,
                ..import
            },
            None => {
                let import = self.open(*key, handle, now)?;
                #[cfg(any(test, feature = "headless-renderer"))]
                {
                    self.imports_made += 1;
                }
                import
            }
        };
        // Direct3D keeps a texture until the commands that use it have finished.
        if self.imports.len() == MAX_IMPORTS {
            self.imports.remove(0);
        }
        self.imports.push(import.clone());
        let [width, height] = import.size;
        anyhow::ensure!(
            (1..=width).contains(&surface.width) && (1..=height).contains(&surface.height),
            "its picture of {}x{} pixels isn't within its texture of {width}x{height}",
            surface.width,
            surface.height,
        );
        Ok(import)
    }

    fn open(&self, key: u64, handle: &Arc<OwnedHandle>, now: Instant) -> Result<Import> {
        let device: ID3D11Device1 = self
            .device
            .cast()
            .context("video needs Direct3D 11.1. Updating the graphics driver may help")?;
        // SAFETY: The handle is open for as long as `handle` is borrowed.
        let opened = unsafe {
            device.OpenSharedResource1::<ID3D11Texture2D>(HANDLE(handle.as_raw_handle()))
        };
        let texture = opened.map_err(|error| {
            // SAFETY: The call has no preconditions.
            if let Err(reason) = unsafe { self.device.GetDeviceRemovedReason() } {
                return anyhow::anyhow!("the window's GPU was reset or removed ({reason})");
            }
            let gpu = self.gpu_name();
            anyhow::anyhow!(
                "{gpu} can't open its texture ({error}). It was probably decoded on another GPU. \
                 Decode it on the window's GPU, {gpu}"
            )
        })?;
        let mut description = D3D11_TEXTURE2D_DESC::default();
        // SAFETY: The output outlives the call.
        unsafe { texture.GetDesc(&mut description) };
        anyhow::ensure!(
            description.Format == DXGI_FORMAT_NV12 && description.ArraySize == 1,
            "its texture isn't a single NV12 picture (DXGI format {}, {} pictures)",
            description.Format.0,
            description.ArraySize,
        );
        Ok(Import {
            key,
            handle: handle.clone(),
            size: [description.Width, description.Height],
            mutex: texture
                .cast()
                .context("its texture isn't shared with a keyed mutex")?,
            planes: Planes {
                luma: self.view(&texture, DXGI_FORMAT_R8_UNORM)?,
                chroma: self.view(&texture, DXGI_FORMAT_R8G8_UNORM)?,
            },
            last_drawn: now,
        })
    }

    /// Views one plane of an NV12 texture. The format selects it.
    fn view(
        &self,
        texture: &ID3D11Texture2D,
        format: DXGI_FORMAT,
    ) -> Result<Option<ID3D11ShaderResourceView>> {
        let description = D3D11_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
            Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D11_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                },
            },
        };
        let mut view = None;
        // SAFETY: The description matches the texture, and the output outlives the call.
        unsafe {
            self.device
                .CreateShaderResourceView(texture, Some(&description), Some(&mut view))
        }
        .with_context(|| {
            format!(
                "{} can't read NV12 textures. Updating the graphics driver may help",
                self.gpu_name()
            )
        })?;
        Ok(view)
    }

    fn gpu_name(&self) -> String {
        // SAFETY: The call has no preconditions.
        match unsafe { self.adapter.GetDesc1() } {
            Ok(description) => String::from_utf16_lossy(&description.Description)
                .trim_end_matches('\0')
                .to_owned(),
            Err(_) => "the window's GPU".to_owned(),
        }
    }
}

impl VideoFrame {
    /// Locks a texture, unless the frame already has. A mutex can't be locked twice.
    fn lock(&mut self, import: &Import) -> Result<()> {
        if self.locks.iter().all(|lock| lock.0 != import.mutex) {
            self.locks.push(Lock::acquire(&import.mutex)?);
        }
        Ok(())
    }
}

/// Whether both handles refer to one texture. Decoders may duplicate the handle for every frame.
fn same_object(one: &Arc<OwnedHandle>, other: &Arc<OwnedHandle>) -> bool {
    // SAFETY: Both handles are open for as long as they are borrowed.
    Arc::ptr_eq(one, other)
        || unsafe {
            CompareObjectHandles(HANDLE(one.as_raw_handle()), HANDLE(other.as_raw_handle()))
        }
        .as_bool()
}

/// Drops what drawn frames keep alive, once the GPU has finished them.
///
/// Waits on a thread, because the last frame before a window goes idle or closes has no later one
/// that could check. The thread ends when the renderer is gone and all of its frames are finished.
#[derive(Default)]
struct Releaser {
    frames: Option<mpsc::Sender<DrawnFrame>>,
}

struct DrawnFrame {
    finished: OwnedHandle,
    device: ID3D11Device,
    keep_alive: Vec<Arc<dyn Any + Send + Sync>>,
}

impl Releaser {
    fn release_after_gpu(
        &mut self,
        device: &ID3D11Device,
        keep_alive: Vec<Arc<dyn Any + Send + Sync>>,
    ) {
        let finished = match signal_when_finished(device) {
            Ok(finished) => finished,
            Err(error) => {
                // Only happens when the device was lost, and then nothing reads the frame.
                log::warn!("Can't tell when a video frame is drawn: {error:#}");
                return;
            }
        };
        let frame = DrawnFrame {
            finished,
            device: device.clone(),
            keep_alive,
        };
        let frames = self.frames.get_or_insert_with(|| {
            let (sender, frames) = mpsc::channel::<DrawnFrame>();
            std::thread::Builder::new()
                .name("video frame release".into())
                .spawn(move || frames.into_iter().for_each(DrawnFrame::release))
                .expect("starting a thread");
            sender
        });
        frames.send(frame).ok();
    }
}

impl DrawnFrame {
    fn release(self) {
        // SAFETY: The event is open until `self` is dropped.
        while unsafe { WaitForSingleObject(HANDLE(self.finished.as_raw_handle()), 1000) }
            == WAIT_TIMEOUT
        {
            // SAFETY: The call has no preconditions. A lost device never signals.
            if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                break;
            }
        }
        drop(self.keep_alive);
    }
}

/// Submits the recorded commands, and returns an event that is set when the GPU has run them.
fn signal_when_finished(device: &ID3D11Device) -> Result<OwnedHandle> {
    let device: IDXGIDevice2 = device.cast()?;
    // SAFETY: The call has no preconditions, and nothing else owns the new handle.
    let event = unsafe { OwnedHandle::from_raw_handle(CreateEventW(None, true, false, None)?.0) };
    // SAFETY: The event is open. Direct3D holds a reference of its own to it.
    unsafe { device.EnqueueSetEvent(HANDLE(event.as_raw_handle())) }?;
    Ok(event)
}
