//! Paints NV12 frames in GPU memory with [`Window::paint_video`] and checks the window's pixels.
//!
//! On Linux these tests need a GPU with a Vulkan driver and a DRM render node, and fail without
//! one. On Windows, Direct3D's software adapter is enough.
#![cfg(any(target_os = "linux", target_os = "windows"))]

/// Allocates the frames and names the renderer that draws them.
#[cfg_attr(target_os = "linux", path = "video_surface/linux.rs")]
#[cfg_attr(target_os = "windows", path = "video_surface/windows.rs")]
mod platform;

use std::{
    any::Any,
    cell::RefCell,
    rc::Rc,
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc},
    time::Duration,
};

use gpui::{
    AnyWindowHandle, AppContext as _, BgraImage, Bounds, ContentMask, Context, Corners,
    DevicePixels, Entity, IntoElement, PaintSurface, ParentElement as _, Pixels, PlatformAtlas,
    PlatformHeadlessRenderer, Render, ScaledPixels, Scene, Size, Styled as _, TestAppContext,
    VideoAdapter, VideoColor, VideoSurface, Window, canvas, div, point, px, rgb, scaled, size,
};
use platform::Renderer;

const BACKGROUND: u32 = 0x0000ff;
const WHITE: [u8; 3] = [255, 255, 255];
const BLACK: [u8; 3] = [0, 0, 0];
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
fn rounds_the_corners() {
    let mut player = Player::new(64);
    let frame = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    let image = player.paint(vec![Painting {
        corner_radii: Corners {
            top_left: px(32.),
            ..Corners::default()
        },
        ..Painting::new(frame, square(64))
    }]);
    // The arc crosses the diagonal at 32 - 32 / sqrt(2), which is 9.4.
    assert_eq!(pixel(&image, 0, 0), BLUE);
    assert_eq!(pixel(&image, 7, 7), BLUE);
    assert_eq!(pixel(&image, 11, 11), WHITE);
    for (x, y) in [(63, 0), (0, 63), (63, 63), (32, 0), (0, 32)] {
        assert_eq!(pixel(&image, x, y), WHITE, "pixel ({x}, {y})");
    }
}

/// The left half of the picture is white and the right one black.
#[test]
fn shows_a_part_with_corners_of_its_own() {
    let mut player = Player::new(64);
    let halves = |x: usize, _| if x < 32 { 255 } else { 0 };
    let frame = player.frame(1, 64, 64, VideoColor::Bt709Full, halves, gray);
    let middle = Bounds::new(point(px(16.), px(0.)), size(px(32.), px(64.)));
    let image = player.paint(vec![Painting {
        shows: Some(middle),
        corner_radii: Corners::all(px(16.)),
        ..Painting::new(frame, square(64))
    }]);
    assert_pixels(&image, 0..16, BLUE, 0);
    assert_pixels(&image, 48..64, BLUE, 0);
    assert_eq!(pixel(&image, 17, 1), BLUE);
    assert_eq!(pixel(&image, 46, 62), BLUE);
    assert_eq!(pixel(&image, 20, 32), WHITE);
    assert_eq!(pixel(&image, 30, 1), WHITE);
    assert_eq!(pixel(&image, 44, 32), BLACK);
}

#[test]
fn fades_with_the_element_around_it() {
    let mut player = Player::new(64);
    let frame = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    player.set_surroundings(0.5, 1.);
    let image = player.show(frame, square(64), None);
    assert_pixels(&image, 0..64, [128, 128, 255], 1);
}

/// Half as large around the middle, with its corners.
#[test]
fn scales_with_the_element_around_it() {
    let mut player = Player::new(64);
    let frame = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    player.set_surroundings(1., 0.5);
    let image = player.paint(vec![Painting {
        corner_radii: Corners::all(px(32.)),
        ..Painting::new(frame, square(64))
    }]);
    assert_pixels(&image, 0..16, BLUE, 0);
    assert_pixels(&image, 48..64, BLUE, 0);
    assert_eq!(pixel(&image, 32, 32), WHITE);
    assert_eq!(pixel(&image, 17, 17), BLUE);
    assert_eq!(pixel(&image, 32, 17), WHITE);
    assert_eq!(pixel(&image, 32, 14), BLUE);
}

#[test]
fn failed_import_is_reported() {
    let mut player = Player::new(64);
    let good = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    let bad = Arc::new(VideoSurface {
        width: 64,
        height: 64,
        color: VideoColor::Bt709Full,
        source: platform::unusable(&good.source, 2),
    });

    let image = player.show(bad, square(64), None);
    assert_pixels(&image, 0..64, BLUE, 0);
    let error = player.take_error().expect("the failed import is reported");
    let gpu = platform::gpu_name(&player.adapter());
    for part in ["another GPU", &gpu] {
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
        assert!((1..=64).contains(&cached), "{cached} cached imports");
    }
    player.hide();
    assert_eq!(player.cached_imports(), 0, "no video is shown any more");
}

/// Each decoder has a pool of its own, so the buffers add up.
#[test]
fn imports_the_buffers_of_several_videos_once() {
    let mut player = Player::new(64);
    let pools: Vec<Vec<_>> = (0..4)
        .map(|video| {
            (0..8)
                .map(|buffer| {
                    let key = video * 8 + buffer;
                    player.frame(key, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray)
                })
                .collect()
        })
        .collect();
    for frame in 0..24 {
        let paintings = pools
            .iter()
            .map(|pool| Painting::new(pool[frame % pool.len()].clone(), square(64)))
            .collect();
        player.paint(paintings);
    }
    assert_eq!(player.imports_made(), 32);
}

/// While another video goes on, so that the window never is without one.
#[test]
fn frees_the_buffers_of_a_closed_video() {
    let mut player = Player::new(64);
    let open = player.frame(0, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    for key in 1..=8 {
        let closed = player.frame(key, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
        player.paint(vec![
            Painting::new(open.clone(), square(64)),
            Painting::new(closed, square(64)),
        ]);
    }
    assert_eq!(player.cached_imports(), 9);
    std::thread::sleep(Duration::from_millis(1100));
    player.show(open, square(64), None);
    assert_eq!(player.cached_imports(), 1);
    assert_eq!(player.imports_made(), 9, "the open video keeps its buffer");
}

/// Buffers come back every few frames, and importing one takes time.
#[test]
fn imports_a_buffer_once() {
    let mut player = Player::new(64);
    let frame = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    for _ in 0..3 {
        let image = player.show(frame.clone(), square(64), None);
        assert_pixels(&image, 0..64, WHITE, 1);
    }
    // Decoders may export a new handle of the same buffer for every frame.
    let exported_again = Arc::new(VideoSurface {
        width: 64,
        height: 64,
        color: VideoColor::Bt709Full,
        source: platform::exported_again(&frame.source),
    });
    let image = player.show(exported_again, square(64), None);
    assert_pixels(&image, 0..64, WHITE, 1);
    assert_eq!(player.imports_made(), 1);
}

/// A decoder that restarts may count its keys from the beginning.
#[test]
fn shows_another_buffer_under_an_old_key() {
    let mut player = Player::new(64);
    let white = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    let image = player.show(white, square(64), None);
    assert_pixels(&image, 0..64, WHITE, 1);
    let black = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 0, gray);
    let image = player.show(black, square(64), None);
    assert_pixels(&image, 0..64, BLACK, 1);
    assert_eq!(player.cached_imports(), 1, "the old buffer is let go");
}

/// Both pictures are in one buffer, so that only their size tells them apart.
#[test]
fn shows_another_size_under_an_old_key() {
    let mut player = Player::new(64);
    let white_above_black = |_, y| if y < 32 { 255 } else { 0 };
    let whole = player.frame(1, 64, 64, VideoColor::Bt709Full, white_above_black, gray);
    let upper_half = Arc::new(VideoSurface {
        width: 64,
        height: 32,
        color: VideoColor::Bt709Full,
        source: platform::exported_again(&whole.source),
    });
    player.show(whole, square(64), None);
    let image = player.show(upper_half, square(64), None);
    assert_pixels(&image, 0..64, WHITE, 1);
}

#[test]
fn shows_each_of_two_videos() {
    let mut player = Player::new(64);
    let white = player.frame(1, 64, 64, VideoColor::Bt709Full, |_, _| 255, gray);
    let black = player.frame(2, 64, 64, VideoColor::Bt709Full, |_, _| 0, gray);
    let half = |x| Bounds::new(point(px(x), px(0.)), size(px(32.), px(64.)));
    // The second round draws from the cache.
    for _ in 0..2 {
        let image = player.paint(vec![
            Painting::new(white.clone(), half(0.)),
            Painting::new(black.clone(), half(32.)),
        ]);
        assert_pixels(&image, 0..32, WHITE, 1);
        assert_pixels(&image, 32..64, BLACK, 1);
    }
    assert_eq!(player.imports_made(), 2);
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
    let mut player = Player::new(64);
    let dropped = draw_slowly(&mut player);
    assert_eq!(dropped.try_recv(), Err(mpsc::TryRecvError::Empty));
    // Nothing is drawn after it, so the renderer has to notice by itself.
    dropped
        .recv_timeout(Duration::from_secs(30))
        .expect("the frame is released once it is drawn");
}

#[test]
fn releases_the_frame_after_its_window_closed() {
    let mut player = Player::new(64);
    let dropped = draw_slowly(&mut player);
    // Other tests stay locked out, because anything they draw would release the frame.
    let Player {
        cx,
        view,
        renderer,
        _queue,
        ..
    } = player;
    assert_eq!(dropped.try_recv(), Err(mpsc::TryRecvError::Empty));
    drop((view, cx, renderer));
    // Direct3D waits for the GPU when the renderer goes, so the frame may be released by now.
    match dropped.try_recv() {
        Ok(()) if cfg!(target_os = "windows") => return,
        not_yet => assert_eq!(not_yet, Err(mpsc::TryRecvError::Empty)),
    }
    dropped
        .recv_timeout(Duration::from_secs(30))
        .expect("the frame is released once it is drawn");
}

/// Submits a video frame that the GPU is busy with for longer than submitting it takes. The
/// returned channel receives a message when the frame's `keep_alive` is dropped.
fn draw_slowly(player: &mut Player) -> mpsc::Receiver<()> {
    struct ReportDrop(mpsc::Sender<()>);
    impl Drop for ReportDrop {
        fn drop(&mut self) {
            self.0.send(()).ok();
        }
    }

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
    // Covering a large target many times takes the GPU a while.
    let mut scene = Scene::default();
    for _ in 0..200 {
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            visible_bounds: bounds,
            corner_radii: Corners::default(),
            opacity: 1.,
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
    dropped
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

/// A window whose root paints video frames on a blue background.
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
            Renderer::new().expect("these tests need a GPU"),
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
                cx.new(|_| PlayerView {
                    paintings: Vec::new(),
                    opacity: 1.,
                    scale: 1.,
                })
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
        Arc::new(VideoSurface {
            width: width as u32,
            height: height as u32,
            color,
            source: platform::frame(&self.adapter(), key, width, height, luma, chroma),
        })
    }

    fn show(
        &mut self,
        surface: Arc<VideoSurface>,
        bounds: Bounds<Pixels>,
        mask: Option<Bounds<Pixels>>,
    ) -> BgraImage {
        self.paint(vec![Painting {
            mask,
            ..Painting::new(surface, bounds)
        }])
    }

    /// Of the element that paints the next frames.
    fn set_surroundings(&mut self, opacity: f32, scale: f32) {
        self.cx.update(|cx| {
            self.view
                .update(cx, |view, _| (view.opacity, view.scale) = (opacity, scale))
        });
    }

    fn hide(&mut self) -> BgraImage {
        self.paint(Vec::new())
    }

    fn paint(&mut self, paintings: Vec<Painting>) -> BgraImage {
        self.cx.update(|cx| {
            self.view.update(cx, |view, cx| {
                view.paintings = paintings;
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

    fn imports_made(&self) -> usize {
        self.renderer.0.borrow().video_imports_made()
    }
}

#[derive(Clone)]
struct Painting {
    surface: Arc<VideoSurface>,
    keep_alive: Arc<dyn Any + Send + Sync>,
    bounds: Bounds<Pixels>,
    /// What can be seen of it, if not all.
    shows: Option<Bounds<Pixels>>,
    corner_radii: Corners<Pixels>,
    mask: Option<Bounds<Pixels>>,
}

impl Painting {
    fn new(surface: Arc<VideoSurface>, bounds: Bounds<Pixels>) -> Self {
        Self {
            surface,
            keep_alive: Arc::new(()),
            bounds,
            shows: None,
            corner_radii: Corners::default(),
            mask: None,
        }
    }
}

struct PlayerView {
    paintings: Vec<Painting>,
    opacity: f32,
    scale: f32,
}

impl Render for PlayerView {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let paintings = self.paintings.clone();
        let videos = canvas(
            |_, _, _| (),
            move |_, _, window, _| {
                for painting in paintings {
                    let mask = painting.mask.map(|bounds| ContentMask { bounds });
                    window.with_content_mask(mask, |window| {
                        window.paint_video(
                            painting.shows.unwrap_or(painting.bounds),
                            painting.bounds,
                            painting.corner_radii,
                            painting.surface,
                            painting.keep_alive,
                        )
                    });
                }
            },
        )
        .size_full();
        div().size_full().bg(rgb(BACKGROUND)).child(scaled(
            self.scale,
            div().size_full().opacity(self.opacity).child(videos),
        ))
    }
}

/// Lets a test look into the renderer that its window draws with.
#[derive(Clone)]
struct SharedRenderer(Rc<RefCell<Renderer>>);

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

fn square(side: u16) -> Bounds<Pixels> {
    let side = px(f32::from(side));
    Bounds::new(point(px(0.), px(0.)), size(side, side))
}

fn pixel(image: &BgraImage, x: usize, y: usize) -> [u8; 3] {
    let width = i32::from(image.size().width) as usize;
    let [blue, green, red, _] = image.pixels()[y * width + x];
    [red, green, blue]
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
