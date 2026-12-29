//! Frames in DMABufs.

use std::{fs::File, os::fd::OwnedFd, path::PathBuf, sync::Arc};

use gbm::{BufferObjectFlags, Format, Modifier};
use gpui::{VideoAdapter, VideoSource};
pub(crate) use gpui_renderer_wgpu::WgpuHeadlessRenderer as Renderer;

/// Allocates an NV12 frame on the window's GPU.
pub(crate) fn frame(
    adapter: &VideoAdapter,
    key: u64,
    width: usize,
    height: usize,
    luma: impl Fn(usize, usize) -> u8,
    chroma: impl Fn(usize) -> [u8; 2],
) -> VideoSource {
    let render_node = adapter
        .render_node
        .clone()
        .expect("these tests need a GPU with a DRM render node; a software renderer has none");
    let (fd, stride) = nv12_buffer(render_node, width, height, luma, chroma);
    VideoSource::Dmabuf {
        key,
        fd: Arc::new(fd),
        modifier: Modifier::Linear.into(),
        planes: [(0, stride), (stride * height as u64, stride)],
    }
}

/// The same buffer and key with a new file descriptor.
pub(crate) fn exported_again(source: &VideoSource) -> VideoSource {
    let VideoSource::Dmabuf {
        key,
        fd,
        modifier,
        planes,
    } = source;
    VideoSource::Dmabuf {
        key: *key,
        fd: Arc::new(fd.try_clone().expect("duplicating the file descriptor")),
        modifier: *modifier,
        planes: *planes,
    }
}

/// A frame that the window's GPU can't open.
pub(crate) fn unusable(source: &VideoSource, key: u64) -> VideoSource {
    let VideoSource::Dmabuf { fd, planes, .. } = source;
    VideoSource::Dmabuf {
        key,
        fd: fd.clone(),
        modifier: Modifier::Invalid.into(),
        planes: *planes,
    }
}

/// What an error calls the window's GPU.
pub(crate) fn gpu_name(adapter: &VideoAdapter) -> String {
    let render_node = adapter.render_node.as_ref().expect("a render node");
    render_node.to_string_lossy().into_owned()
}

/// Allocates a linear buffer that holds a luma plane followed by a chroma plane, and returns it
/// with its stride. GBM drivers don't agree on NV12, so the buffer is a taller single-channel one.
fn nv12_buffer(
    render_node: PathBuf,
    width: usize,
    height: usize,
    luma: impl Fn(usize, usize) -> u8,
    chroma: impl Fn(usize) -> [u8; 2],
) -> (OwnedFd, u64) {
    let node = File::options()
        .read(true)
        .write(true)
        .open(&render_node)
        .unwrap_or_else(|error| panic!("opening {}: {error}", render_node.display()));
    let device = gbm::Device::new(node).expect("creating a GBM device");
    let row = width.next_multiple_of(2);
    let rows = height + height.div_ceil(2);
    let mut buffer = device
        .create_buffer_object::<()>(
            row as u32,
            rows as u32,
            Format::R8,
            BufferObjectFlags::LINEAR,
        )
        .expect("allocating a linear GBM buffer");
    buffer
        .map_mut(0, 0, row as u32, rows as u32, |mapped| {
            let stride = mapped.stride() as usize;
            for (y, line) in mapped.buffer_mut().chunks_mut(stride).enumerate() {
                for (x, byte) in line[..row].iter_mut().enumerate() {
                    *byte = if y < height {
                        luma(x, y)
                    } else {
                        chroma(x / 2)[x % 2]
                    };
                }
            }
        })
        .expect("mapping the GBM buffer");
    let fd = buffer.fd().expect("exporting the GBM buffer");
    (fd, u64::from(buffer.stride()))
}
