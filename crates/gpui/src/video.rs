//! Video frames that live in GPU memory, drawn with [`Window::paint_video`](crate::Window::paint_video).

/// The color encoding of a [`VideoSurface`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoColor {
    /// BT.709 with luma in 16..=235 and chroma in 16..=240, as most HD video is encoded.
    Bt709Limited,
    /// BT.709 with luma and chroma in 0..=255.
    Bt709Full,
}

/// A video frame in GPU memory.
#[derive(Debug)]
pub struct VideoSurface {
    /// Width of the picture in luma pixels. May be odd.
    pub width: u32,
    /// Height of the picture in luma pixels. May be odd.
    pub height: u32,
    /// How the frame encodes colors.
    pub color: VideoColor,
    /// Where the frame's pixels are.
    pub source: VideoSource,
}

/// The memory of a [`VideoSurface`].
///
/// Platforms that can't draw video yet have no variant, so no frame can be made for them.
#[derive(Debug)]
pub enum VideoSource {
    /// An NV12 frame in one Linux DMABuf.
    ///
    /// The commands that write the frame must have been submitted to the GPU before it is
    /// painted. They don't need to have finished: the window waits for the write fences the
    /// kernel tracks for the buffer.
    #[cfg(target_os = "linux")]
    Dmabuf {
        /// Identifies the buffer, not the picture in it. Frames that reuse a buffer should reuse
        /// its key, so that it is imported once. Keys must be unique across all decoders whose
        /// frames a window paints: buffers that share a key are imported again for every frame.
        key: u64,
        /// The DMABuf.
        fd: std::sync::Arc<std::os::fd::OwnedFd>,
        /// The DRM format modifier that describes the memory layout.
        modifier: u64,
        /// Offset and stride in bytes of the luma plane and of the interleaved chroma plane.
        planes: [(u64, u64); 2],
    },
    /// An NV12 texture shared between Direct3D 11 devices, created with
    /// `D3D11_RESOURCE_MISC_SHARED_NTHANDLE` and `D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX`.
    ///
    /// The picture is the texture's top left corner. The texture may be larger, as decoders pad
    /// theirs and NV12 has no odd sizes.
    ///
    /// Writers must hold the texture's keyed mutex with key 0 and release it with key 0. The
    /// window does the same while it draws. The commands that write the frame don't need to have
    /// finished when it is painted, because the mutex makes the GPU wait for them.
    #[cfg(target_os = "windows")]
    SharedNv12 {
        /// Identifies the texture, not the picture in it. Frames that reuse a texture should
        /// reuse its key, so that it is opened once. Keys must be unique across all decoders
        /// whose frames a window paints: textures that share a key are opened again for every
        /// frame.
        key: u64,
        /// The texture's NT handle, from `IDXGIResource1::CreateSharedHandle`.
        handle: std::sync::Arc<std::os::windows::io::OwnedHandle>,
    },
}

/// The GPU a window draws with. Video has to be decoded on the same one to be painted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VideoAdapter {
    /// The GPU's DRM render node, such as `/dev/dri/renderD128`. `None` when the window draws
    /// without a hardware Vulkan driver, and then it can't paint video.
    #[cfg(target_os = "linux")]
    pub render_node: Option<std::path::PathBuf>,
    /// The locally unique identifier of the GPU's DXGI adapter, with `LUID::HighPart` in the
    /// upper half. `None` when the window draws without Direct3D, and then it can't paint video.
    #[cfg(target_os = "windows")]
    pub luid: Option<i64>,
}

/// The most samples per axis that shrinking averages for one pixel.
#[cfg(any(target_os = "linux", target_os = "windows"))]
const MAX_TAPS: u32 = 8;

/// What a renderer's shader needs to draw a video besides its planes and bounds.
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[derive(Clone, Copy, Debug)]
pub struct VideoSampling {
    /// The rows map `(y, cb, cr, 1)` to red, green and blue.
    pub ycbcr_to_rgb: [[f32; 4]; 3],
    /// The picture's size in luma pixels.
    pub source_size: [f32; 2],
    /// How many luma samples per axis to average for one drawn pixel.
    pub luma_taps: [u32; 2],
    /// How many chroma samples per axis to average for one drawn pixel.
    pub chroma_taps: [u32; 2],
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl VideoSampling {
    /// Describes how to draw `surface` stretched to `drawn_size` device pixels.
    pub fn new(surface: &VideoSurface, drawn_size: [f32; 2]) -> Self {
        let source_size = [surface.width as f32, surface.height as f32];
        let [luma_taps, chroma_taps] = [1., 2.].map(|subsampling| {
            [0, 1].map(|axis| taps(source_size[axis] / subsampling / drawn_size[axis]))
        });
        Self {
            ycbcr_to_rgb: ycbcr_to_rgb(surface.color),
            source_size,
            luma_taps,
            chroma_taps,
        }
    }
}

/// How many samples cover `texels` texels along one axis. The slack keeps rounding from
/// softening a frame that is drawn at its own size.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn taps(texels: f32) -> u32 {
    ((texels - 0.01).ceil() as u32).clamp(1, MAX_TAPS)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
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
