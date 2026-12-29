//! Frames in shared Direct3D 11 textures.

use std::{
    os::windows::io::{FromRawHandle, OwnedHandle},
    slice,
    sync::Arc,
    thread,
    time::Duration,
};

use gpui::{VideoAdapter, VideoColor, VideoSource, VideoSurface};
pub(crate) use gpui_renderer_d3d11::D3D11HeadlessRenderer as Renderer;
use windows::{
    Win32::{
        Foundation::{HMODULE, LUID},
        Graphics::{
            Direct3D::D3D_DRIVER_TYPE_UNKNOWN,
            Direct3D11::{
                D3D11_BIND_SHADER_RESOURCE, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX, D3D11_RESOURCE_MISC_SHARED_NTHANDLE,
                D3D11_SDK_VERSION, D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE2D_DESC,
                D3D11_USAGE_DEFAULT, D3D11_USAGE_IMMUTABLE, D3D11CreateDevice, ID3D11Device,
                ID3D11DeviceContext, ID3D11Texture2D,
            },
            Dxgi::{
                Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC},
                CreateDXGIFactory1, DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE,
                IDXGIAdapter1, IDXGIFactory4, IDXGIKeyedMutex, IDXGIResource1,
            },
        },
        System::Threading::{CreateEventW, INFINITE},
    },
    core::Interface,
};

use super::{BLACK, BLUE, Player, WHITE, assert_pixels, gray, square};

/// Allocates an NV12 frame on the window's GPU.
pub(crate) fn frame(
    adapter: &VideoAdapter,
    key: u64,
    width: usize,
    height: usize,
    luma: impl Fn(usize, usize) -> u8,
    chroma: impl Fn(usize) -> [u8; 2],
) -> VideoSource {
    let texture = SharedTexture::new(adapter, width, height);
    texture.lock();
    texture.write(luma, chroma);
    texture.unlock();
    texture.source(key)
}

/// The same texture and key with a new handle.
pub(crate) fn exported_again(source: &VideoSource) -> VideoSource {
    let VideoSource::SharedNv12 { key, handle } = source;
    VideoSource::SharedNv12 {
        key: *key,
        handle: Arc::new(handle.try_clone().expect("duplicating the handle")),
    }
}

/// A frame that the window's GPU can't open. Direct3D fails in the same way for a texture of
/// another GPU as for a handle that isn't a texture.
pub(crate) fn unusable(_: &VideoSource, key: u64) -> VideoSource {
    // SAFETY: The call has no preconditions, and nothing else owns the new handle.
    let handle = unsafe {
        let event = CreateEventW(None, false, false, None).expect("creating an event");
        OwnedHandle::from_raw_handle(event.0)
    };
    VideoSource::SharedNv12 {
        key,
        handle: Arc::new(handle),
    }
}

/// What an error calls the window's GPU.
pub(crate) fn gpu_name(adapter: &VideoAdapter) -> String {
    // SAFETY: The adapter is a valid interface.
    let description = unsafe { dxgi_adapter(adapter).GetDesc1() }.expect("describing the adapter");
    let name = String::from_utf16_lossy(&description.Description);
    name.trim_end_matches('\0').to_owned()
}

/// The decoder still writes when the window draws.
#[test]
fn waits_for_the_decoder() {
    let mut player = Player::new(64);
    let texture = SharedTexture::new(&player.adapter(), 64, 64);
    texture.lock();
    texture.write(|_, _| 0, gray);
    let video = surface(texture.source(1));
    let decoder = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        texture.write(|_, _| 255, gray);
        texture.unlock();
    });
    let image = player.show(video, square(64), None);
    assert_pixels(&image, 0..64, WHITE, 1);
    assert_eq!(player.take_error(), None);
    decoder.join().expect("the decoder finishes");
}

#[test]
fn a_frame_that_never_finishes_is_reported() {
    let mut player = Player::new(64);
    let texture = SharedTexture::new(&player.adapter(), 64, 64);
    texture.lock();
    texture.write(|_, _| 255, gray);
    let video = surface(texture.source(1));
    let image = player.show(video.clone(), square(64), None);
    assert_pixels(&image, 0..64, BLUE, 0);
    let error = player
        .take_error()
        .expect("the unfinished frame is reported");
    assert!(error.contains("didn't finish"), "{error}");

    texture.unlock();
    let image = player.show(video, square(64), None);
    assert_pixels(&image, 0..64, WHITE, 1);
}

/// The window has to give the texture back, or the decoder could never write to it again.
#[test]
fn the_decoder_can_reuse_a_drawn_texture() {
    let mut player = Player::new(64);
    let texture = SharedTexture::new(&player.adapter(), 64, 64);
    let video = surface(texture.source(1));
    for (luma, expected) in [(255, WHITE), (0, BLACK), (255, WHITE)] {
        texture.lock();
        texture.write(|_, _| luma, gray);
        texture.unlock();
        let image = player.show(video.clone(), square(64), None);
        assert_pixels(&image, 0..64, expected, 1);
    }
    assert_eq!(player.imports_made(), 1);
}

/// Decoders pad their textures. The padding must not bleed into the picture's edge.
#[test]
fn padding_is_not_shown() {
    let mut player = Player::new(64);
    let adapter = player.adapter();
    let picture = |x: usize, y: usize| if x < 16 && y < 16 { 255 } else { 0 };
    let source = frame(&adapter, 1, 32, 32, picture, gray);
    let video = Arc::new(VideoSurface {
        width: 16,
        height: 16,
        color: VideoColor::Bt709Full,
        source,
    });
    let image = player.show(video, square(64), None);
    assert_pixels(&image, 0..64, WHITE, 1);
}

/// Laptops with two GPUs: the frame lies on the one that doesn't draw the window.
#[test]
fn surface_of_another_adapter_is_reported() {
    let mut player = Player::new(64);
    let Some(other) = another_adapter(&player.adapter()) else {
        eprintln!("skipped: this machine has no second adapter with memory of its own");
        return;
    };
    let source = frame(&other, 1, 64, 64, |_, _| 255, gray);

    let image = player.show(surface(source), square(64), None);
    assert_pixels(&image, 0..64, BLUE, 0);
    let error = player.take_error().expect("the failed import is reported");
    assert!(error.contains("another GPU"), "{error}");
}

/// Software adapters open the textures of each other, so one of the two has to be a GPU.
fn another_adapter(adapter: &VideoAdapter) -> Option<VideoAdapter> {
    const MICROSOFT: u32 = 0x1414;
    let is_gpu = |adapter: &IDXGIAdapter1| {
        // SAFETY: The call has no preconditions.
        unsafe { adapter.GetDesc1() }.is_ok_and(|description| description.VendorId != MICROSOFT)
    };
    let window_has_gpu = is_gpu(&dxgi_adapter(adapter));
    // SAFETY: The calls have no preconditions. The enumeration fails behind the last adapter.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("creating a DXGI factory");
        let mut adapters = (0..).map_while(|index| factory.EnumAdapters1(index).ok());
        adapters.find_map(|other| {
            let LUID { LowPart, HighPart } = other.GetDesc1().ok()?.AdapterLuid;
            let luid = Some(i64::from(HighPart) << 32 | i64::from(LowPart));
            let differs = luid != adapter.luid && (window_has_gpu || is_gpu(&other));
            differs.then_some(VideoAdapter { luid })
        })
    }
}

fn surface(source: VideoSource) -> Arc<VideoSurface> {
    Arc::new(VideoSurface {
        width: 64,
        height: 64,
        color: VideoColor::Bt709Full,
        source,
    })
}

/// A texture on a device of its own, like that of a decoder.
struct SharedTexture {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    texture: ID3D11Texture2D,
    width: usize,
    height: usize,
}

impl SharedTexture {
    fn new(adapter: &VideoAdapter, width: usize, height: usize) -> Self {
        let mut device = None;
        let mut context = None;
        // SAFETY: The adapter is valid, and both outputs outlive the call.
        unsafe {
            D3D11CreateDevice(
                &dxgi_adapter(adapter),
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
        }
        .expect("creating a device");
        let device = device.expect("a device");
        let shared =
            D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0 | D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX.0;
        let texture = create_texture(
            &device,
            &D3D11_TEXTURE2D_DESC {
                Usage: D3D11_USAGE_DEFAULT,
                MiscFlags: shared as u32,
                ..description(width, height)
            },
            None,
        );
        Self {
            device,
            context: context.expect("a context"),
            texture,
            width,
            height,
        }
    }

    fn source(&self, key: u64) -> VideoSource {
        let resource: IDXGIResource1 = self.texture.cast().expect("a DXGI resource");
        let access = DXGI_SHARED_RESOURCE_READ.0 | DXGI_SHARED_RESOURCE_WRITE.0;
        // SAFETY: The texture was created for NT handles, and nothing else owns the new one.
        let handle = unsafe {
            let handle = resource
                .CreateSharedHandle(None, access, None)
                .expect("sharing the texture");
            OwnedHandle::from_raw_handle(handle.0)
        };
        VideoSource::SharedNv12 {
            key,
            handle: Arc::new(handle),
        }
    }

    fn lock(&self) {
        // SAFETY: The texture has a keyed mutex.
        unsafe { self.mutex().AcquireSync(0, INFINITE) }.expect("locking the texture");
    }

    fn unlock(&self) {
        // SAFETY: The caller locked the texture.
        unsafe { self.mutex().ReleaseSync(0) }.expect("unlocking the texture");
    }

    fn mutex(&self) -> IDXGIKeyedMutex {
        self.texture.cast().expect("a keyed mutex")
    }

    /// Fills the texture, which the caller has locked. `luma` and `chroma` are in the same places
    /// as in a DMABuf.
    fn write(&self, luma: impl Fn(usize, usize) -> u8, chroma: impl Fn(usize) -> [u8; 2]) {
        let stride = self.width.next_multiple_of(2);
        let rows = self.height.next_multiple_of(2);
        let mut pixels = Vec::with_capacity(stride * rows * 3 / 2);
        for y in 0..rows {
            pixels.extend((0..stride).map(|x| luma(x, y)));
        }
        for _ in 0..rows / 2 {
            pixels.extend((0..stride / 2).flat_map(&chroma));
        }
        let picture = create_texture(
            &self.device,
            &D3D11_TEXTURE2D_DESC {
                Usage: D3D11_USAGE_IMMUTABLE,
                ..description(self.width, self.height)
            },
            Some(&D3D11_SUBRESOURCE_DATA {
                pSysMem: pixels.as_ptr().cast(),
                SysMemPitch: stride as u32,
                SysMemSlicePitch: 0,
            }),
        );
        // SAFETY: Both textures belong to this device and have the same size and format.
        unsafe { self.context.CopyResource(&self.texture, &picture) };
    }
}

fn description(width: usize, height: usize) -> D3D11_TEXTURE2D_DESC {
    D3D11_TEXTURE2D_DESC {
        Width: width.next_multiple_of(2) as u32,
        Height: height.next_multiple_of(2) as u32,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_NV12,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        ..Default::default()
    }
}

fn create_texture(
    device: &ID3D11Device,
    description: &D3D11_TEXTURE2D_DESC,
    pixels: Option<&D3D11_SUBRESOURCE_DATA>,
) -> ID3D11Texture2D {
    let mut texture = None;
    // SAFETY: `pixels` covers the described texture, and the output outlives the call.
    unsafe {
        device.CreateTexture2D(
            description,
            pixels.map(|pixels| slice::from_ref(pixels).as_ptr()),
            Some(&mut texture),
        )
    }
    .expect("creating a texture");
    texture.expect("a texture")
}

fn dxgi_adapter(adapter: &VideoAdapter) -> IDXGIAdapter1 {
    let luid = adapter.luid.expect("the window draws with Direct3D");
    let luid = LUID {
        LowPart: luid as u32,
        HighPart: (luid >> 32) as i32,
    };
    // SAFETY: The calls have no preconditions.
    unsafe {
        CreateDXGIFactory1::<IDXGIFactory4>()
            .and_then(|factory| factory.EnumAdapterByLuid(luid))
            .expect("the window's adapter exists")
    }
}
