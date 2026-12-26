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
}

/// The GPU a window draws with. Video has to be decoded on the same one to be painted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VideoAdapter {
    /// The GPU's DRM render node, such as `/dev/dri/renderD128`. `None` when the window draws
    /// without a hardware Vulkan driver, and then it can't paint video.
    #[cfg(target_os = "linux")]
    pub render_node: Option<std::path::PathBuf>,
}
