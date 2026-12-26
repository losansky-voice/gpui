//! Paints NV12 DMABufs with [`Window::paint_video`] and checks the pixels of the window.
//!
//! These tests need a GPU with a Vulkan driver and a DRM render node, and fail without one.
#![cfg(target_os = "linux")]

use std::{
    any::Any,
    cell::RefCell,
    fs::File,
    os::fd::OwnedFd,
    path::PathBuf,
    rc::Rc,
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc},
    time::Duration,
};

use gbm::{BufferObjectFlags, Format, Modifier};
use gpui::{
    AnyWindowHandle, AppContext as _, BgraImage, Bounds, ContentMask, Context, DevicePixels,
    Entity, IntoElement, PaintSurface, Pixels, PlatformAtlas, PlatformHeadlessRenderer, Render,
    ScaledPixels, Scene, Size, Styled as _, TestAppContext, VideoAdapter, VideoColor, VideoSource,
    VideoSurface, Window, canvas, fill, point, px, rgb, size,
};
use gpui_renderer_wgpu::WgpuHeadlessRenderer;

const BACKGROUND: u32 = 0x0000ff;
const WHITE: [u8; 3] = [255, 255, 255];
const BLUE: [u8; 3] = [0, 0, 255];
/// Chroma without color.
fn gray(_: usize) -> [u8; 2] {
    [128, 128]
}

#[test]
fn bt709_limited_red_is_red() {
    let mut player = Player::new(64);
    let frame = player.frame(
        1,
        64,
        64,
        VideoColor::Bt709Limited,
        |_, _| 63,
        |_| [102, 240],
    );
    let image = player.show(frame, square(64), None);
    assert_pixels(&image, 0..64, [255, 0, 0], 3);
}

#[test]
fn bt709_full_white_is_white() {
    let mut player = Player::new(64);
    let frame = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    let image = player.show(frame, square(64), None);
    assert_pixels(&image, 0..64, WHITE, 1);
}

#[test]
fn shrinks_by_averaging() {
    let mut player = Player::new(64);
    let checkerboard = |x: usize, y: usize| if (x + y).is_multiple_of(2) { 16 } else { 235 };
    let frame = player.frame(1, 256, 256, VideoColor::Bt709Limited, checkerboard, gray);
    let image = player.show(frame, square(64), None);
    assert_pixels(&image, 0..64, [128, 128, 128], 6);
}

#[test]
fn respects_the_content_mask() {
    let mut player = Player::new(64);
    let frame = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    let left_half = Bounds::new(point(px(0.), px(0.)), size(px(32.), px(64.)));
    let image = player.show(frame, square(64), Some(left_half));
    assert_pixels(&image, 0..32, WHITE, 1);
    assert_pixels(&image, 32..64, BLUE, 0);
}

#[test]
fn failed_import_is_reported() {
    let mut player = Player::new(64);
    let good = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    let VideoSource::Dmabuf { fd, planes, .. } = &good.source;
    let bad = Arc::new(VideoSurface {
        width: 64,
        height: 64,
        color: VideoColor::Bt709Full,
        source: VideoSource::Dmabuf {
            key: 2,
            fd: fd.clone(),
            modifier: Modifier::Invalid.into(),
            planes: *planes,
        },
    });

    let image = player.show(bad, square(64), None);
    assert_pixels(&image, 0..64, BLUE, 0);
    let error = player.take_error().expect("the failed import is reported");
    let render_node = player.adapter().render_node.expect("a render node");
    for part in ["another GPU", &*render_node.to_string_lossy()] {
        assert!(error.contains(part), "{part:?} is missing in: {error}");
    }
    assert_eq!(player.take_error(), None, "an error is reported once");

    let image = player.show(good, square(64), None);
    assert_pixels(&image, 0..64, WHITE, 1);
    assert_eq!(player.take_error(), None);
}

#[test]
fn frees_old_buffers() {
    let mut player = Player::new(64);
    for key in 0..200 {
        let frame = player.frame(key, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
        let image = player.show(frame, square(64), None);
        assert_pixels(&image, 0..64, WHITE, 1);
        let cached = player.cached_imports();
        assert!((1..=16).contains(&cached), "{cached} cached imports");
    }
    player.hide();
    assert_eq!(player.cached_imports(), 0, "no video is shown any more");
}

/// The checkerboard also averages out when only the pixels around the center are sampled. Here
/// those are all dark.
#[test]
fn shrinks_by_averaging_every_source_pixel() {
    let mut player = Player::new(64);
    let stripes = |x: usize, _| if x.is_multiple_of(4) { 255 } else { 0 };
    let frame = player.frame(1, 256, 256, VideoColor::Bt709Full, stripes, gray);
    let image = player.show(frame, square(64), None);
    assert_pixels(&image, 0..64, [64, 64, 64], 2);
}

/// The last chroma texel of an odd size covers a pixel beyond the picture. It still has to line
/// up with the luma pixels, of which the last two blend it with its neighbor.
#[test]
fn aligns_chroma_of_odd_sizes() {
    let mut player = Player::new(63);
    let last_is_red = |x: usize| if x == 31 { [128, 178] } else { [128, 128] };
    let frame = player.frame(1, 63, 63, VideoColor::Bt709Full, |_, _| 128, last_is_red);
    let image = player.show(frame, square(63), None);
    assert_pixels(&image, 0..61, [128, 128, 128], 1);
    assert_pixels(&image, 61..62, [148, 122, 128], 2);
    assert_pixels(&image, 62..63, [187, 110, 128], 2);
}

/// Draws the scene without a window, which would hold on to the frame as well.
#[test]
fn keeps_the_frame_until_the_gpu_has_drawn_it() {
    struct ReportDrop(mpsc::Sender<()>);
    impl Drop for ReportDrop {
        fn drop(&mut self) {
            self.0.send(()).ok();
        }
    }

    let mut player = Player::new(64);
    let video = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    let (sender, dropped) = mpsc::channel();
    let keep_alive: Arc<dyn Any + Send + Sync> = Arc::new(ReportDrop(sender));
    let side = 4096;
    let bounds = Bounds::new(
        point(ScaledPixels::from(0.), ScaledPixels::from(0.)),
        size(
            ScaledPixels::from(side as f32),
            ScaledPixels::from(side as f32),
        ),
    );
    // Covering a large target many times keeps the GPU busy for longer than submitting takes.
    let mut scene = Scene::default();
    for _ in 0..200 {
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            video: video.clone(),
            keep_alive: keep_alive.clone(),
        });
    }
    drop(keep_alive);
    scene.finish();
    let target = size(DevicePixels(side), DevicePixels(side));
    let mut renderer = player.renderer.clone();
    renderer
        .render_scene(&scene, target)
        .expect("drawing the scene");
    drop(scene);

    assert_eq!(dropped.try_recv(), Err(mpsc::TryRecvError::Empty));
    // Nothing is drawn after it, so the renderer has to notice by itself.
    dropped
        .recv_timeout(Duration::from_secs(30))
        .expect("the frame is released once it is drawn");
}

#[test]
fn does_not_request_frames() {
    let mut player = Player::new(64);
    let frame = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    player.show(frame, square(64), None);
    player.cx.run_until_parked_with_frame();
    let window = player
        .cx
        .platform()
        .window(player.window)
        .expect("the window is open");
    let draws = window.draw_count();
    for _ in 0..3 {
        player.cx.run_until_parked_with_frame();
    }
    assert_eq!(window.draw_count(), draws);
}

/// A window whose root paints at most one video frame on a blue background.
struct Player {
    cx: TestAppContext,
    window: AnyWindowHandle,
    view: Entity<PlayerView>,
    renderer: SharedRenderer,
    /// The windows of a process share one GPU queue, and only one thread may submit video to it.
    _queue: MutexGuard<'static, ()>,
}

impl Player {
    /// Opens a square offscreen window with sides of `side` device pixels.
    fn new(side: u16) -> Self {
        static QUEUE: Mutex<()> = Mutex::new(());
        let queue = QUEUE.lock().unwrap_or_else(PoisonError::into_inner);
        let renderer = SharedRenderer(Rc::new(RefCell::new(
            WgpuHeadlessRenderer::new().expect("these tests need a GPU"),
        )));
        let cx = TestAppContext::builder()
            .with_renderer_factory({
                let renderer = renderer.clone();
                move || Ok(Some(Box::new(renderer.clone())))
            })
            .build();
        let side = px(f32::from(side));
        let window = cx
            .open_headless_window(size(side, side), |_, cx| {
                cx.new(|_| PlayerView { painting: None })
            })
            .expect("opening an offscreen window");
        let view = window.entity(&cx).expect("the window has a root view");
        let window = AnyWindowHandle::from(window);
        cx.platform()
            .window(window)
            .expect("the window is open")
            .simulate_scale_factor_change(1.);
        Self {
            cx,
            window,
            view,
            renderer,
            _queue: queue,
        }
    }

    /// Allocates an NV12 frame on the window's GPU.
    fn frame(
        &mut self,
        key: u64,
        width: usize,
        height: usize,
        color: VideoColor,
        luma: impl Fn(usize, usize) -> u8,
        chroma: impl Fn(usize) -> [u8; 2],
    ) -> Arc<VideoSurface> {
        let render_node = self
            .adapter()
            .render_node
            .expect("these tests need a GPU with a DRM render node; a software renderer has none");
        let (fd, stride) = nv12_buffer(render_node, width, height, luma, chroma);
        Arc::new(VideoSurface {
            width: width as u32,
            height: height as u32,
            color,
            source: VideoSource::Dmabuf {
                key,
                fd: Arc::new(fd),
                modifier: Modifier::Linear.into(),
                planes: [(0, stride), (stride * height as u64, stride)],
            },
        })
    }

    fn show(
        &mut self,
        surface: Arc<VideoSurface>,
        bounds: Bounds<Pixels>,
        mask: Option<Bounds<Pixels>>,
    ) -> BgraImage {
        self.paint(Some(Painting {
            surface,
            keep_alive: Arc::new(()),
            bounds,
            mask,
        }))
    }

    fn hide(&mut self) -> BgraImage {
        self.paint(None)
    }

    fn paint(&mut self, painting: Option<Painting>) -> BgraImage {
        self.cx.update(|cx| {
            self.view.update(cx, |view, cx| {
                view.painting = painting;
                cx.notify();
            })
        });
        self.cx
            .capture_screenshot(self.window)
            .expect("reading the window back")
    }

    fn adapter(&mut self) -> VideoAdapter {
        self.cx
            .update_window(self.window, |_, window, _| window.video_adapter())
            .expect("the window is open")
    }

    fn take_error(&mut self) -> Option<String> {
        self.cx
            .update_window(self.window, |_, window, _| window.take_video_error())
            .expect("the window is open")
    }

    fn cached_imports(&self) -> usize {
        self.renderer.0.borrow().cached_video_imports()
    }
}

#[derive(Clone)]
struct Painting {
    surface: Arc<VideoSurface>,
    keep_alive: Arc<dyn Any + Send + Sync>,
    bounds: Bounds<Pixels>,
    mask: Option<Bounds<Pixels>>,
}

struct PlayerView {
    painting: Option<Painting>,
}

impl Render for PlayerView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let painting = self.painting.clone();
        canvas(
            |_, _, _| (),
            move |bounds, _, window, _| {
                window.paint_quad(fill(bounds, rgb(BACKGROUND)));
                if let Some(painting) = painting {
                    let mask = painting.mask.map(|bounds| ContentMask { bounds });
                    window.with_content_mask(mask, |window| {
                        window.paint_video(painting.bounds, painting.surface, painting.keep_alive)
                    });
                }
            },
        )
        .size_full()
    }
}

/// Lets a test look into the renderer that its window draws with.
#[derive(Clone)]
struct SharedRenderer(Rc<RefCell<WgpuHeadlessRenderer>>);

impl PlatformHeadlessRenderer for SharedRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<BgraImage> {
        self.0.borrow_mut().render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.0.borrow_mut().render_scene(scene, size)
    }

    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.0.borrow().sprite_atlas()
    }

    fn video_adapter(&self) -> VideoAdapter {
        self.0.borrow().video_adapter()
    }

    fn take_video_error(&mut self) -> Option<String> {
        self.0.borrow_mut().take_video_error()
    }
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

fn square(side: u16) -> Bounds<Pixels> {
    let side = px(f32::from(side));
    Bounds::new(point(px(0.), px(0.)), size(side, side))
}

/// Checks every pixel in the given columns against an RGB color.
#[track_caller]
fn assert_pixels(
    image: &BgraImage,
    columns: std::ops::Range<usize>,
    expected: [u8; 3],
    tolerance: u8,
) {
    let width = i32::from(image.size().width) as usize;
    for (index, &[blue, green, red, _]) in image.pixels().iter().enumerate() {
        let (x, y) = (index % width, index / width);
        let actual = [red, green, blue];
        let matches = actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| actual.abs_diff(expected) <= tolerance);
        assert!(
            !columns.contains(&x) || matches,
            "pixel ({x}, {y}) is {actual:?}, expected {expected:?} within {tolerance}"
        );
    }
}
